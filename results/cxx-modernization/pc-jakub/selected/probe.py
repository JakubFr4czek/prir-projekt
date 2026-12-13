"""Run in the x64 MSVC developer shell from the benchmark scratch directory."""
import json
from pathlib import Path
import subprocess
import xml.etree.ElementTree as ET

root = Path.cwd()
fixture = root / "compiler-fixture"
fixture.mkdir(exist_ok=True)
source = root / "src-selected/src/seq/engine_seq.cpp"
build = root / "b-selected"
common = ["cl", "/nologo", "/std:c++latest", "/EHsc", "/O2", "/Ob2", "/DNDEBUG", "/MD",
          "/I" + str(root / "src-selected/include")]


def execute(command):
    print(subprocess.list2cmdline(command), flush=True)
    subprocess.run(command, check=True, cwd=fixture)


def preprocess(flags, tag):
    output = fixture / (tag + ".i")
    execute([*common, *flags, "/P", "/Fi" + str(output), str(source)])
    text = output.read_text(errors="replace")
    if tag == "native":
        print(next(line for line in text.splitlines() if 'message("MSVC __cpp_lib_mdspan=' in line), flush=True)
    assert ("using Pixels = std::mdspan" in text) == (tag == "native")
    assert ("GrayIn pixels_of(GrayIn image)" in text) == (tag == "fallback")
    print(tag, "production Sobel branch verified", flush=True)


# Replay the exact product compile command, requesting only preprocessor output.
commands = json.loads((build / "compile_commands.json").read_text())
command, = (entry for entry in commands if Path(entry["file"]) == source)
preprocessed = fixture / "product.i"
replay = command["command"] + " /P " + subprocess.list2cmdline(["/Fi" + str(preprocessed)])
print(replay, flush=True)
subprocess.run(replay, cwd=command["directory"], check=True)
text = preprocessed.read_text(errors="replace")
assert "using Pixels = std::mdspan" in text and "GrayIn pixels_of(GrayIn image)" not in text
print("Unmodified product compile command selected the strided mdspan branch", flush=True)

native = fixture / "feature.hpp"
native.write_text("""#include <version>
#if !defined(__cpp_lib_mdspan) || __cpp_lib_mdspan < 202207L
#error MSVC mdspan feature missing
#endif
#define STRING_IMPL(x) #x
#define STRING_VALUE(x) STRING_IMPL(x)
#pragma message("MSVC __cpp_lib_mdspan=" STRING_VALUE(__cpp_lib_mdspan))
""")
preprocess(["/FI" + str(native)], "native")
missing = fixture / "missing.hpp"
missing.write_text("#include <version>\n#undef __cpp_lib_mdspan\n")
(fixture / "mdspan").write_text('#error Fallback attempted to include <mdspan>\n')
flags = ["/FI" + str(missing), "/I" + str(fixture)]
preprocess(flags, "fallback")
obj = fixture / "engine-fallback.obj"
execute([*common, *flags, "/c", str(source), "/Fo" + str(obj)])
tests = sorted((build / "CMakeFiles/pipeline_tests.dir/tests").glob("*.obj"))
assert len(tests) == 8
exe = fixture / "host-tests.exe"
execute(["link", "/NOLOGO", "/SUBSYSTEM:CONSOLE", "/OUT:" + str(exe), str(obj), *map(str, tests),
         str(build / "pipeline_core.lib"), str(build / "lib/gtest_main.lib"), str(build / "lib/gtest.lib")])
xml = fixture / "fallback.xml"
execute([str(exe), "--gtest_output=xml:" + str(xml)])
suite = ET.parse(xml).getroot()
assert int(suite.get("tests")) > 0 and all(int(suite.get(k)) == 0 for k in ("failures", "disabled", "errors"))
assert any(t.get("name") == "GradientReadsPaddedRectangularView" and t.get("result") == "completed"
           for t in suite.iter("testcase"))
print("Fallback host tests passed:", suite.get("tests"))
