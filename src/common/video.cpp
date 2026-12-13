#include "video.hpp"

#include <cstddef>
#include <cstdint>
#include <new>
#include <stdexcept>
#include <string>

extern "C" {
#include <libavcodec/avcodec.h>
#include <libavformat/avformat.h>
#include <libswscale/swscale.h>
}

namespace {

// FFmpeg reports a failure as a negative return code. This turns it into an exception that
// carries FFmpeg's description of the error, and passes other results through.
int check(int result, const std::string& what) {
    if (result < 0) {
        char reason[AV_ERROR_MAX_STRING_SIZE] = {};
        av_strerror(result, reason, sizeof(reason));
        throw std::runtime_error(what + ": " + reason);
    }
    return result;
}

// Deleters that let std::unique_ptr own FFmpeg objects, so they are released on every exit path.
struct FormatDeleter {
    void operator()(AVFormatContext* format) const { avformat_close_input(&format); }
};
struct CodecDeleter {
    void operator()(AVCodecContext* codec) const { avcodec_free_context(&codec); }
};
struct PacketDeleter {
    void operator()(AVPacket* packet) const { av_packet_free(&packet); }
};
struct FrameDeleter {
    void operator()(AVFrame* frame) const { av_frame_free(&frame); }
};
struct ScalerDeleter {
    void operator()(SwsContext* scaler) const { sws_freeContext(scaler); }
};
using ScalerPtr = std::unique_ptr<SwsContext, ScalerDeleter>;

// An output file is released differently from an input one: the file is closed separately.
struct OutputDeleter {
    void operator()(AVFormatContext* format) const {
        if (!(format->oformat->flags & AVFMT_NOFILE))
            avio_closep(&format->pb);
        avformat_free_context(format);
    }
};

// These flags make swscale use its reference C code instead of CPU-specific optimizations, whose
// rounding can differ slightly. The conversion then gives the same bytes regardless of the CPU.
constexpr int kScalerFlags = SWS_ACCURATE_RND | SWS_BITEXACT;

class VideoSource final : public FrameSource {
public:
    explicit VideoSource(const std::filesystem::path& file) {
        const std::string name = file.string();

        AVFormatContext* format = nullptr;
        check(avformat_open_input(&format, name.c_str(), nullptr, nullptr), "cannot open " + name);
        format_.reset(format);
        check(avformat_find_stream_info(format, nullptr), "cannot read the streams of " + name);
        const AVCodec* codec = nullptr;
        stream_ = check(av_find_best_stream(format, AVMEDIA_TYPE_VIDEO, -1, -1, &codec, 0),
                        "cannot find a video stream to decode in " + name);

        decoder_.reset(avcodec_alloc_context3(codec));
        packet_.reset(av_packet_alloc());
        frame_.reset(av_frame_alloc());
        if (!decoder_ || !packet_ || !frame_)
            throw std::bad_alloc();
        check(avcodec_parameters_to_context(decoder_.get(), format->streams[stream_]->codecpar),
              "cannot configure the decoder of " + name);
        check(avcodec_open2(decoder_.get(), codec, nullptr), "cannot open the decoder of " + name);
    }

    bool next(Image<uint8_t>& gray, RgbImage* rgb) override {
        if (!decode())
            return false;

        // swscale converts the decoded picture, which is usually YUV, to gray8 and, when the overlay
        // needs it, to RGB. Every engine gets its input from this one conversion.
        const int width = frame_->width;
        const int height = frame_->height;
        if (gray.width != width || gray.height != height)
            gray = Image<uint8_t>(width, height);
        convert(to_gray_, AV_PIX_FMT_GRAY8, gray.pixels.data(), width);
        if (rgb) {
            rgb->width = width;
            rgb->height = height;
            rgb->rgb.resize(std::size_t(width) * std::size_t(height) * 3);
            convert(to_rgb_, AV_PIX_FMT_RGB24, rgb->rgb.data(), width * 3);
        }
        return true;
    }

    // Some containers do not store the average tempo; then the common 30 frames per second is used.
    FrameRate fps() const override {
        const AVRational rate = format_->streams[stream_]->avg_frame_rate;
        if (rate.num <= 0 || rate.den <= 0)
            return {30, 1};
        return {rate.num, rate.den};
    }

private:
    // The decoder is fed packets until it returns a picture. It keeps several pictures buffered,
    // so at the end of the file an empty packet tells it to hand out the remaining ones.
    bool decode() {
        for (;;) {
            const int received = avcodec_receive_frame(decoder_.get(), frame_.get());
            if (received == 0)
                return true;
            if (received == AVERROR_EOF)
                return false;
            if (received != AVERROR(EAGAIN))
                check(received, "cannot decode the video");

            // The decoder needs more input: the next packet of the video stream, or the end of the file.
            int read = 0;
            do {
                av_packet_unref(packet_.get());
                read = av_read_frame(format_.get(), packet_.get());
            } while (read == 0 && packet_->stream_index != stream_);
            if (read != AVERROR_EOF)
                check(read, "cannot read the video file");
            check(avcodec_send_packet(decoder_.get(), read == 0 ? packet_.get() : nullptr),
                  "cannot decode the video");
            av_packet_unref(packet_.get());
        }
    }

    // Converts the decoded frame into a buffer of the caller whose rows are `stride` bytes apart.
    // The scaler is created for the first frame and reused while the frame size and format stay the same.
    void convert(ScalerPtr& scaler, AVPixelFormat format, uint8_t* out, int stride) {
        const AVFrame& in = *frame_;
        const auto in_format = static_cast<AVPixelFormat>(in.format);
        scaler.reset(sws_getCachedContext(scaler.release(), in.width, in.height, in_format,
                                          in.width, in.height, format, kScalerFlags, nullptr,
                                          nullptr, nullptr));
        if (!scaler)
            throw std::runtime_error("cannot convert the pixel format of the video");
        uint8_t* const planes[4] = {out};
        const int strides[4] = {stride};
        check(sws_scale(scaler.get(), in.data, in.linesize, 0, in.height, planes, strides),
              "cannot convert a video frame");
    }

    std::unique_ptr<AVFormatContext, FormatDeleter> format_;
    std::unique_ptr<AVCodecContext, CodecDeleter> decoder_;
    std::unique_ptr<AVPacket, PacketDeleter> packet_;
    std::unique_ptr<AVFrame, FrameDeleter> frame_;
    ScalerPtr to_gray_;
    ScalerPtr to_rgb_;
    int stream_ = -1;
};

} // namespace

// Pictures go RGB → YUV420P (swscale) → H.264 packets (encoder) → container file (muxer).
struct VideoWriter::Encoder {
    std::unique_ptr<AVFormatContext, OutputDeleter> format;
    std::unique_ptr<AVCodecContext, CodecDeleter> codec;
    std::unique_ptr<AVFrame, FrameDeleter> frame;
    std::unique_ptr<AVPacket, PacketDeleter> packet;
    ScalerPtr to_yuv;
    AVStream* stream = nullptr;
    int64_t next_pts = 0;

    // Moves every packet the encoder has ready into the file. Packet times are counted in the
    // time base of the encoder, so they are converted to the time base of the stream first.
    void write_packets() {
        for (;;) {
            const int received = avcodec_receive_packet(codec.get(), packet.get());
            if (received == AVERROR(EAGAIN) || received == AVERROR_EOF)
                return;
            check(received, "cannot encode the video");
            av_packet_rescale_ts(packet.get(), codec->time_base, stream->time_base);
            packet->stream_index = stream->index;
            check(av_interleaved_write_frame(format.get(), packet.get()), "cannot write the video");
        }
    }
};

VideoWriter::VideoWriter(const std::filesystem::path& file, int width, int height, FrameRate fps)
    : encoder_(std::make_unique<Encoder>()) {
    const std::string name = file.string();
    // libx264 stores colors at half the resolution (YUV 4:2:0), so it refuses odd sizes.
    if (width % 2 != 0 || height % 2 != 0)
        throw std::runtime_error(
            "the overlay video needs an even width and height, the frames are " +
            std::to_string(width) + "x" + std::to_string(height));
    Encoder& e = *encoder_;
    // libx264 prints statistics of the encoding at the info level, which would bury the program's output.
    av_log_set_level(AV_LOG_WARNING);

    AVFormatContext* format = nullptr;
    check(avformat_alloc_output_context2(&format, nullptr, nullptr, name.c_str()),
          "cannot create the video file " + name);
    e.format.reset(format);
    e.stream = avformat_new_stream(format, nullptr);
    const AVCodec* codec = avcodec_find_encoder_by_name("libx264");
    if (!codec)
        throw std::runtime_error("FFmpeg was built without the libx264 encoder");
    e.codec.reset(avcodec_alloc_context3(codec));
    e.frame.reset(av_frame_alloc());
    e.packet.reset(av_packet_alloc());
    if (!e.stream || !e.codec || !e.frame || !e.packet)
        throw std::bad_alloc();

    // Frame i gets the timestamp i in the time base 1/fps, so it is shown at i / fps seconds.
    e.codec->width = width;
    e.codec->height = height;
    e.codec->pix_fmt = AV_PIX_FMT_YUV420P;
    // swscale converts RGB with the BT.601 matrix into the limited range 16..235; players need to
    // know that to restore the same colors.
    e.codec->colorspace = AVCOL_SPC_BT470BG;
    e.codec->color_range = AVCOL_RANGE_MPEG;
    e.codec->time_base = AVRational{fps.den, fps.num};
    e.codec->framerate = AVRational{fps.num, fps.den};
    // MP4 keeps the encoder settings once in the file header instead of before every key frame.
    if (format->oformat->flags & AVFMT_GLOBALHEADER)
        e.codec->flags |= AV_CODEC_FLAG_GLOBAL_HEADER;
    check(avcodec_open2(e.codec.get(), codec, nullptr),
          "cannot open the H.264 encoder for " + name);
    check(avcodec_parameters_from_context(e.stream->codecpar, e.codec.get()),
          "cannot configure the video stream of " + name);
    e.stream->time_base = e.codec->time_base;
    // Without the tempo on the stream the MP4 muxer ends the film one frame early, after the
    // timestamp of the last frame instead of after its duration.
    e.stream->avg_frame_rate = e.codec->framerate;

    e.frame->format = AV_PIX_FMT_YUV420P;
    e.frame->width = width;
    e.frame->height = height;
    check(av_frame_get_buffer(e.frame.get(), 0), "cannot allocate a video frame");
    e.to_yuv.reset(sws_getContext(width, height, AV_PIX_FMT_RGB24, width, height,
                                  AV_PIX_FMT_YUV420P, kScalerFlags, nullptr, nullptr, nullptr));
    if (!e.to_yuv)
        throw std::runtime_error("cannot convert RGB frames to YUV");

    if (!(format->oformat->flags & AVFMT_NOFILE))
        check(avio_open(&format->pb, name.c_str(), AVIO_FLAG_WRITE), "cannot open " + name);
    check(avformat_write_header(format, nullptr), "cannot write the header of " + name);
}

VideoWriter::~VideoWriter() = default;

void VideoWriter::write(const RgbImage& rgb) {
    Encoder& e = *encoder_;
    if (rgb.width != e.codec->width || rgb.height != e.codec->height)
        throw std::runtime_error("all frames of the overlay video must have the same size");
    // The encoder may still hold the previous picture, so it gets a buffer it does not use.
    check(av_frame_make_writable(e.frame.get()), "cannot prepare a video frame");
    const uint8_t* const planes[4] = {rgb.rgb.data()};
    const int strides[4] = {rgb.width * 3};
    check(
        sws_scale(e.to_yuv.get(), planes, strides, 0, rgb.height, e.frame->data, e.frame->linesize),
        "cannot convert a video frame");
    e.frame->pts = e.next_pts++;
    check(avcodec_send_frame(e.codec.get(), e.frame.get()), "cannot encode the video");
    e.write_packets();
}

void VideoWriter::finish() {
    Encoder& e = *encoder_;
    // An empty frame tells the encoder that the input has ended, so it hands out the frames it holds.
    check(avcodec_send_frame(e.codec.get(), nullptr), "cannot encode the video");
    e.write_packets();
    check(av_write_trailer(e.format.get()), "cannot complete the video file");
}

std::unique_ptr<FrameSource> open_video(const std::filesystem::path& file) {
    return std::make_unique<VideoSource>(file);
}
