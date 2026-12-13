# Sprawozdanie końcowe: maski krawędzi dla nakładek AR na CPU, MPI i GPU

Sprawozdanie dotyczy projektu R01, potoku obrazu dla nakładek AR: rozmycia Gaussa, detekcji krawędzi operatorem Sobela i progowania maski, zaimplementowanych w OpenMP, MPI i CUDA. Odpowiada na dwa pytania z tematu: czy wszystkie implementacje dają tę samą maskę oraz czy łączenie etapów i ograniczenie transferów poprawia opóźnienie klatki. Wszystkie liczby pochodzą z jednego przebiegu skryptu `scripts/run_experiments.sh`, zapisanego w [`results/experiments`](../results/experiments), i można je odtworzyć skryptem `scripts/reproduce.sh`. Angielska wersja sprawozdania znajduje się w pliku [`report.md`](report.md).

**Podsumowanie.** Wszystkie silniki dały identyczne maski we wszystkich zmierzonych przypadkach. Na karcie RTX 4060 połączone jądro F3 liczy maskę 1080p z P95 równym 1,04 ms, czyli 49 razy szybciej niż jeden rdzeń CPU i 12 razy szybciej niż OpenMP na 12 wątkach. Trzymanie danych na GPU obniża opóźnienie 2,4 razy względem kopiowania każdego obrazu pośredniego, a łączenie etapów obniża je o kolejne 38 %. Cały program osiąga jednak tylko około 24 klatek na sekundę w 1080p, ponieważ dekodowanie i kodowanie wideo zajmują około 88 % jego czasu.

## Stanowisko pomiarowe

Wszystkie pomiary wykonano na jednym komputerze stacjonarnym z systemem Windows 11 i WSL 2 (Ubuntu 26.04, jądro 6.6.87):

| Element | Wartość |
| --- | --- |
| CPU | AMD Ryzen 5 8400F, 6 rdzeni, 12 wątków |
| RAM | 31 GB dostępne dla WSL |
| GPU | NVIDIA GeForce RTX 4060, 8 GB, sterownik 621.14; `cudaGetDeviceProperties` zgłasza pod WSL jeden silnik kopiujący |
| Zegary GPU | zablokowane poleceniami `nvidia-smi -lgc 2400,2400` i `-lmc 8501,8501`, odczytane jako P2, 2400 MHz (rdzeń) i 8251 MHz (pamięć) |
| Kompilatory | GCC 15.2 z `-O3`, CUDA 13.3, Open MPI 5.0.10 |
| Wideo | FFmpeg 8.0.1 (libavcodec 62.11), libx264 dla filmów wyjściowych |

Powód zablokowania zegarów GPU opisano w punkcie [Zegary GPU i oszczędzanie energii](#zegary-gpu-i-oszczędzanie-energii).

Manifest każdego etapu zapisuje dane maszyny, flagi kompilacji i stan GPU, dzięki czemu każdy wynik można powiązać z warunkami pomiaru.

## Dane

W etapie poprawności użyto syntetycznych klatek o nieparzystych rozmiarach 7×5, 33×17, 97×61 i 641×359, z silnym szumem nałożonym na obraz testowy. Dzięki temu każdy próg znajduje krawędzie, a żaden rozmiar nie dzieli się na całe kafle GPU ani na równe bloki wierszy.

Do pomiarów użyto trzech naturalnych scen po 250 klatek:

| Scena | Zawartość | Źródło |
| --- | --- | --- |
| `crowd_run` | dużo drobnych krawędzi w ruchu: tłum biegaczy | materiały testowe Xiph, sekwencja SVT, 3840×2160, 50 Hz |
| `old_town_cross` | spokojniejszy obraz: powolna panorama miasta | materiały testowe Xiph, sekwencja SVT, 3840×2160, 50 Hz |
| `own` | własne krótkie nagranie stolika z książkami z kamerki USB | 864×480, 15 Hz |

Każdą scenę przeskalowano jeden raz do 640×480 (z przycięciem do 4:3), 1280×720, 1920×1080 i 3840×2160, zakodowano jako film H.264 i zdekodowano do klatek PGM w formacie gray8 samym programem (`scripts/prepare_data.sh`). Własne nagranie ma tylko 864×480, ponieważ kamerka przekazana do WSL przez USB/IP nie daje większych klatek, więc jego wyższe rozdzielczości są powiększeniem i nie zawierają drobniejszych szczegółów. Każdy zestaw danych ma plik `manifest.json` ze źródłem, rozmiarem, liczbą klatek i sumą SHA-256 klatek, a plik `results/experiments/data.txt` wiąże wyniki z tymi sumami.

## Silniki

Potok składa się z rozmycia Gaussa (σ = 1, promień 3), filtru Sobela i progowania (T = 100), liczonych na liczbach całkowitych zgodnie z kontraktem wyniku z README, więc każdy silnik musi dać te same bajty. Obrazy pośrednie to A, rozmycie poziome (2 bajty na piksel), B, obraz rozmyty (1 bajt), oraz D, siła krawędzi (4 bajty):

| Silnik | Sposób działania |
| --- | --- |
| `seq` | wzorzec, jeden rdzeń, wiersz po wierszu |
| `omp` | OpenMP, wiersze każdego etapu podzielone między 12 wątków |
| MPI | `seq` w kilku procesach, każdy z własnymi klatkami wsadu |
| CUDA R | jedno jądro na etap, każdy obraz pośredni kopiowany na hosta i z powrotem |
| CUDA S | jedno jądro na etap, obrazy pośrednie zostają na GPU |
| CUDA F1 | Sobel i progowanie połączone w jedno jądro |
| CUDA F2 | rozmycie pionowe, Sobel i progowanie połączone, na kaflach w pamięci współdzielonej |
| CUDA F3 | cały potok w jednym jądrze |

F2 i F3 domyślnie dzielą klatkę na kafle 32×16 pikseli; w etapie C zmierzono też kafle 16×16, 32×8 i 64×8. Program `pipeline_cuda` może przetwarzać od 1 do 3 klatek jednocześnie. Każdy taki slot ma własne bufory GPU i strumień CUDA, dzięki czemu kopiowanie jednej klatki nakłada się na jądra innej.

## Działanie programu

Program `pipeline` wczytuje film, liczy maskę każdej klatki i rysuje jej krawędzie na obrazie, który koduje do filmu z nakładką:

![Klatka wejściowa, jej maska i film z nakładką](figures/screens/overlay.jpg)

*Klatka sceny `crowd_run` w 1080p przetworzona poleceniem `pipeline --engine cuda --variant F3 --overlay`: klatka wejściowa, maska krawędzi i klatka filmu z nakładką.*

Prototyp `pipeline_live` robi to samo z obrazem z kamery i pokazuje wynik w oknie:

![Prototyp z kamerą USB](figures/screens/live_camera.png)

*`pipeline_live` z kamerką USB w 640×480 i silnikiem OpenMP: krawędzie narysowane na obrazie z kamery oraz widok maski (klawisz m). Pasek stanu pokazuje liczbę klatek na sekundę, opóźnienie ostatniej klatki, liczbę odrzuconych klatek i próg.*

![Wyjście testów i programów](figures/screens/terminal.png)

*Przykładowe uruchomienie testów i programów na klatkach 1080p sceny `crowd_run`, przy domyślnym trybie zasilania GPU, dlatego czasy różnią się od dalszych pomiarów. Maski silnika CUDA i MPI są identyczne.*

## Sposób pomiaru

Dla każdej klatki zmierzono trzy czasy:

| Miara | Od | Do |
| --- | --- | --- |
| C, czas obliczeń | przed pierwszym filtrem | po progowaniu, dane w pamięci urządzenia liczącego; zdarzenia GPU wokół jąder |
| L, opóźnienie maski | klatka jest dostępna | host stwierdza gotową maskę |
| Czas całego potoku | otwarcie filmu wejściowego | zamknięcie filmu z nakładką, po zapisie ostatniej maski |

W wariancie R zdarzenia obejmują także kopiowania między jego jądrami, więc jego C to jądra razem z tymi kopiowaniami. FPS obliczeń to 1000·N / ΣC, gdy klatki się nie nakładają, oraz N podzielone przez czas przebiegu, gdy kilka slotów je nakłada. Ponieważ C obejmuje na GPU tylko jądra, tabele podają też przepustowość, czyli N podzielone przez czas przebiegu, która dla każdego silnika obejmuje kopiowanie i pracę hosta. FPS potoku to liczba klatek podzielona przez czas całego potoku.

Klatki napływały na dwa sposoby. Przy maksymalnym tempie kolejna klatka jest dostępna od razu po przekazaniu poprzedniej, co mierzy przepustowość. Przy emulacji kamery 30 lub 60 Hz klatka i jest dostępna w chwili t0 + i/f niezależnie od tego, czy program jest gotowy, więc czekanie w kolejce wlicza się do jej opóźnienia. Żadna klatka nie była odrzucana.

### Zegary GPU i oszczędzanie energii

Pierwszy przebieg eksperymentów wykonano przy domyślnym trybie zasilania GPU i trzeba go było powtórzyć. Sterownik Windows trzyma kartę w stanie oszczędzania energii P8, dopóki praca CUDA przychodzi krótkimi porcjami z przerwami, i podnosi zegary dopiero po dłuższym pełnym obciążeniu. W trakcie eksperymentów `nvidia-smi` pokazywał przy tym obciążeniu stan P8 i około 375 MHz, wobec maksymalnych 3105 MHz (tych odczytów nie zapisano razem z wynikami). Jedna klatka tego potoku to właśnie taka krótka porcja: w 640×480 jądra trwają ułamek milisekundy, po czym GPU czeka na hosta. Zegar, który dostał przebieg, zależał więc od chwili pomiaru, a nie od wariantu.

Podsumowania etapu B z tego przebiegu zachowano w [`results/unlocked-clocks`](../results/unlocked-clocks). Na głównej scenie jądra każdego wariantu CUDA trwały w małych rozdzielczościach mniej więcej tyle samo, i to długo, a w 3840×2160 ten sam wariant był w części powtórzeń szybki, a w części dwa razy wolniejszy:

| Rozdzielczość | Wariant | Jądra na klatkę, 5 przebiegów, domyślny tryb zasilania [ms] | Jądra na klatkę, zablokowane zegary [ms] |
| --- | --- | --- | --- |
| 640×480 | S | 1,11–1,14 | 0,23 |
| 640×480 | F3 | 1,00–1,03 | 0,12 |
| 1920×1080 | S | 1,46–1,50 | 1,16–1,18 |
| 1920×1080 | F3 | 0,91–1,00 | 0,56–0,57 |
| 3840×2160 | S | 3,87–8,25 | 4,55–4,58 |
| 3840×2160 | F3 | 1,74–3,71 | 2,07–2,08 |

Czas jąder to czas między zdarzeniami GPU wokół jąder jednej klatki, średni z 1000 mierzonych klatek przebiegu, podany od najszybszego do najwolniejszego z 5 przebiegów sceny `crowd_run`. Przy zablokowanych zegarach 5 przebiegów jednego wariantu różni się o mniej niż 2 % w 1080p i 2160p oraz o najwyżej 3,3 % w 640×480.

Pozostałe dwie sceny, zmierzone później w tym samym przebiegu tym samym kodem, dały w 640×480 jądra od sześciu do ośmiu razy szybsze, ponieważ sterownik zdążył już podnieść zegar. Takie liczby porównują stany zasilania, a nie warianty, dlatego ten przebieg odrzucono, a eksperymenty powtórzono przy zegarach zablokowanych z poziomu Windows poleceniami `nvidia-smi -lgc 2400,2400` i `nvidia-smi -lmc 8501,8501`. Manifesty zapisują na początku każdego etapu stan `P2, 2400 MHz, 8251 MHz`.

Wynikają z tego trzy konsekwencje dla wniosków. Po pierwsze, liczby GPU w dalszej części dotyczą karty utrzymywanej w gotowości, a aplikacja AR, której GPU może oszczędzać energię między klatkami, zobaczy dłuższe opóźnienia, głównie w małych rozdzielczościach, gdzie klatka jest za krótka, aby obudzić kartę. Po drugie, dla takiej aplikacji tryb zasilania GPU (na przykład „preferuj maksymalną wydajność” w sterowniku) może mieć większe znaczenie niż wybór między jądrami połączonymi i osobnymi. Po trzecie, 2400 MHz to mniej niż najwyższy zegar, jaki karta osiąga sama: w najszybszych przebiegach przy domyślnym trybie w 3840×2160 jądra S trwały 3,87 ms, a F3 1,74 ms, wobec 4,57 i 2,07 ms przy blokadzie. Wyniki GPU przy blokadzie są więc o około 15–19 % wolniejsze od najlepszych możliwych, a przyspieszenia względem CPU są ostrożne.

### Protokół

Każdy przebieg dekoduje klatki do RAM przed uruchomieniem zegara, wykonuje 100 klatek rozgrzewki i mierzy kolejne 1000, przechodząc cyklicznie przez 250 klatek sceny, więc każda klatka jest użyta cztery razy. Główne porównania powtórzono 5 razy, a pozostałe 3 razy, za każdym razem w innej losowej kolejności; sceny inne niż `crowd_run` zmierzono raz, jako sprawdzenie, czy treść obrazu nie zmienia czasów. Każda tabela podaje medianę z przebiegów, a tam, gdzie to przydatne, zakres od najszybszego do najwolniejszego przebiegu, który jest zakresem, a nie przedziałem ufności. P95 to element o numerze ⌈0,95·N⌉ posortowanych opóźnień (NumPy `inverted_cdf`). Każdą maskę porównano ze wzorcem po zatrzymaniu zegara.

## Poprawność

Obrazy stałe i pojedyncze krawędzie sprawdzają testy jednostkowe w `ctest`: obrazy stałe o jasności 0, 127 i 255 pozostają bez zmian i nie mają krawędzi nawet przy T = 0, skok pionowy, poziomy i ukośny dają krawędzie i pochodne policzone ręcznie, impuls w środku obrazu, w rogu i przy brzegu daje oczekiwane rozmycie, a krawędź przy brzegu pokazuje regułę obsługi brzegów (reflect101); każdy silnik porównano następnie ze wzorcem na tych oraz na losowych obrazach.

W etapie A uruchomiono każdy silnik na klatkach syntetycznych przy progach 0, 50, 100 i 200: `seq`, `omp`, CUDA R, S i F1, F2 i F3 z każdym z czterech kafli, S z dwoma slotami oraz MPI z 2 i 4 procesami. Każda maska każdego silnika jest równa wzorcowi, a maski każdego rozmiaru i progu zawierają krawędzie, od 67 pikseli krawędzi w 10 klatkach 7×5 przy T = 200 do 2,3 miliona, czyli prawie każdego piksela, w 10 klatkach 641×359 przy T = 0, więc żadne porównanie nie dotyczyło pustych obrazów. Obraz rozmyty i obie pochodne Sobela silnika OpenMP są bajt w bajt identyczne z wzorcem. GPU trzyma obrazy pośrednie w pamięci karty, dlatego dla niego porównano maski, przy każdym progu, tutaj oraz na losowych obrazach w `ctest`, który przeszedł wszystkie 154 testy. W etapach B–E żadna zmierzona klatka żadnego silnika, sceny, rozdzielczości, promienia, kafla ani liczby slotów nie różniła się od wzorca ani jednym pikselem; etap F mierzy cały program i nie porównuje jego masek.

## Tabela główna

*Opóźnienie maski od chwili, gdy klatka jest dostępna, do stwierdzenia gotowej maski przez hosta, klatki podawane z maksymalnym tempem (kolejna klatka jest dostępna od razu po przekazaniu poprzedniej). Scena `crowd_run`, σ = 1, r = 3, T = 100, kafel 32×16; mediana z 5 przebiegów po 1000 klatek po 100 klatkach rozgrzewki, P95 z zakresem z przebiegów. FPS obliczeń to 1000·N / ΣC, co na GPU obejmuje jądra (w R także kopiowania pośrednie), a w wierszach z dwoma slotami przepustowość, ponieważ ich klatki się nakładają; przepustowość obejmuje cały przebieg razem z kopiowaniem; FPS potoku dotyczy całego programu z etapu F z filmem na wejściu oraz maskami i filmem z nakładką na wyjściu, który nie ma trybu dwóch slotów, stąd myślnik.*

| Wariant | Rozdzielczość | FPS obliczeń | FPS przepustowości | FPS potoku | P50 maski [ms] | P95 maski [ms] (zakres) | Różne piksele | Zasoby |
|---|---|---|---|---|---|---|---|---|
| seq | 480p | 138 | 138 | 71,5 | 7,163 | 7,856 (7,814–7,988) | 0 | 1 wątek |
| omp | 480p | 635 | 635 | 50,9 | 1,455 | 1,896 (1,860–2,368) | 0 | 12 wątków |
| CUDA R | 480p | 1 336 | 1 119 | 109,5 | 0,860 | 0,929 (0,915–0,930) | 0 | 1 slot |
| CUDA S | 480p | 4 390 | 2 646 | 122,3 | 0,347 | 0,365 (0,361–0,407) | 0 | 1 slot |
| CUDA F1 | 480p | 4 495 | 2 642 | 123,2 | 0,346 | 0,365 (0,361–0,402) | 0 | 1 slot |
| CUDA F2 | 480p | 5 393 | 2 948 | 123,4 | 0,308 | 0,325 (0,320–0,366) | 0 | 1 slot |
| CUDA F3 | 480p | 8 081 | 3 608 | 124,0 | 0,248 | 0,264 (0,263–0,270) | 0 | 1 slot |
| seq | 720p | 45,7 | 45,7 | 25,1 | 21,656 | 22,825 (22,777–22,970) | 0 | 1 wątek |
| omp | 720p | 211 | 211 | 29,1 | 4,490 | 5,535 (5,172–6,668) | 0 | 12 wątków |
| CUDA R | 720p | 580 | 494 | 46,8 | 1,932 | 1,994 (1,985–2,071) | 0 | 1 slot |
| CUDA S | 720p | 1 811 | 1 151 | 49,6 | 0,779 | 0,803 (0,797–0,857) | 0 | 1 slot |
| CUDA F1 | 720p | 1 844 | 1 148 | 49,3 | 0,780 | 0,800 (0,799–0,803) | 0 | 1 slot |
| CUDA F2 | 720p | 2 248 | 1 300 | 50,2 | 0,678 | 0,699 (0,697–0,710) | 0 | 1 slot |
| CUDA F3 | 720p | 3 630 | 1 669 | 50,2 | 0,508 | 0,533 (0,528–0,536) | 0 | 1 slot |
| seq | 1080p | 20,3 | 20,3 | 11,4 | 49,051 | 50,618 (50,523–50,908) | 0 | 1 wątek |
| omp | 1080p | 95,8 | 95,8 | 16,2 | 10,113 | 12,526 (12,017–13,732) | 0 | 12 wątków |
| CUDA R | 1080p | 280 | 239 | 22,5 | 3,957 | 4,055 (3,997–4,157) | 0 | 1 slot |
| CUDA S | 1080p | 857 | 548 | 23,9 | 1,597 | 1,680 (1,634–1,820) | 0 | 1 slot |
| CUDA F1 | 1080p | 876 | 555 | 23,8 | 1,578 | 1,632 (1,611–1,815) | 0 | 1 slot |
| CUDA F2 | 1080p | 1 066 | 629 | 24,0 | 1,370 | 1,415 (1,399–1,477) | 0 | 1 slot |
| CUDA F3 | 1080p | 1 768 | 820 | 24,2 | 0,999 | 1,042 (1,035–1,062) | 0 | 1 slot |
| CUDA S, nakładanie | 1080p | 774 | 774 | – | 2,356 | 2,416 (2,394–2,443) | 0 | 2 sloty |
| seq | 2160p | 5,1 | 5,1 | 2,7 | 196,461 | 199,968 (199,598–221,225) | 0 | 1 wątek |
| omp | 2160p | 23,4 | 23,4 | 4,5 | 40,978 | 50,152 (45,504–52,057) | 0 | 12 wątków |
| CUDA R | 2160p | 73,8 | 62,7 | 5,4 | 14,926 | 15,192 (15,091–15,211) | 0 | 1 slot |
| CUDA S | 2160p | 219 | 142 | 5,6 | 6,040 | 6,195 (6,036–6,248) | 0 | 1 slot |
| CUDA F1 | 2160p | 230 | 146 | 5,6 | 5,817 | 6,034 (5,835–6,100) | 0 | 1 slot |
| CUDA F2 | 2160p | 281 | 167 | 5,7 | 5,005 | 5,194 (5,040–5,294) | 0 | 1 slot |
| CUDA F3 | 2160p | 482 | 221 | 5,7 | 3,574 | 3,648 (3,571–3,665) | 0 | 1 slot |
| CUDA S, nakładanie | 2160p | 198 | 198 | – | 9,105 | 9,475 (9,355–9,592) | 0 | 2 sloty |

Wiersze z dwoma slotami pochodzą z etapu D. Każdy silnik jest dużo szybszy od wzorca sekwencyjnego: w 1080p OpenMP ma 4 razy niższe P95, CUDA S 30 razy, a F3 49 razy. W porównaniu z okresem 16,7 ms kamery 60 Hz P95 przy maksymalnym tempie mieści się dla silnika sekwencyjnego tylko w 480p, dla OpenMP do 1080p, a dla wariantów S–F3 w każdej rozdzielczości, także w 2160p. Przy rzeczywistej emulacji kamery, zmierzonej dla S w etapie D, P95 rośnie o 0,6–1,1 ms i pozostaje wyraźnie poniżej okresu; R w 2160p, z 15,2 ms przy maksymalnym tempie, ma za mały zapas, aby to stwierdzić. Wyjątkiem jest FPS potoku: tam wszystkie warianty GPU dają praktycznie tę samą liczbę, co omówiono w punkcie [Cały program i koszty pomocnicze](#cały-program-i-koszty-pomocnicze).

![P95 wariantów CUDA w zależności od rozdzielczości](figures/p95_resolution.png)

*P95 opóźnienia maski (skala logarytmiczna) wariantów S, F1, F2 i F3 w zależności od rozdzielczości, `crowd_run`, maksymalne tempo, 1 slot; słupki pokazują zakres z 5 przebiegów; linia S leży pod F1.*

## Transfery i łączenie jąder (H1, H2)

**H1 – trzymanie danych na GPU obniża opóźnienie: potwierdzona w każdej rozdzielczości i każdej scenie.** Wariant R po każdym etapie kopiuje A, B i D na hosta i z powrotem, co w 1080p daje około 33 MB na klatkę zamiast 4 MB wejścia i maski. Jego P95 jest 2,4–2,5 razy wyższe niż S w scenie `crowd_run` i 2,2–2,6 razy we wszystkich scenach: 0,93 wobec 0,37 ms w 480p i 15,2 wobec 6,2 ms w 2160p. W całym programie R jest też jedynym wariantem GPU z wyraźnie niższym FPS potoku (22,5 wobec 23,9 w 1080p).

**H2 – łączenie etapów skraca jądra i obniża P95: potwierdzona dla F2, dla F1 tylko marginalnie.** F1 usuwa obraz D o 4 bajtach na piksel i jedno uruchomienie jądra, ale w scenie `crowd_run` jego jądra są tylko o 2–5 % krótsze niż w S, a P95 najwyżej o 3 % niższe; w 4 z 8 pojedynczych przebiegów na pozostałych scenach jego P95 było wyższe, o 0,2–7 %. F2, który dodatkowo liczy rozmycie pionowe w pamięci współdzielonej, skraca jądra o 18–22 % i obniża P95 o 11–16 % w scenie `crowd_run` (1,42 wobec 1,68 ms w 1080p) oraz o 11–21 % w pojedynczych przebiegach pozostałych scen. Maski są we wszystkich przypadkach identyczne. To, że F1 zyskuje tak mało, a F2 jedną piątą, wskazuje, że koszt S leży głównie w rozmyciu pionowym, które dla każdego piksela czyta 7 wierszy A z pamięci globalnej, a nie w zapisie i odczycie D.

Część opóźnienia w ogóle nie jest obliczeniami. W 480p jądra F3 trwają 0,12 ms, ale przepustowość wynosi tylko 3608 klatek na sekundę, więc około 0,15 ms na klatkę zajmują kopiowanie i host; w 2160p kopiowanie 8 MB w jedną i 8 MB w drugą stronę kosztuje około 2,4 ms. Dlatego zysk z łączenia etapów jest w opóźnieniu mniejszy niż w czasie jąder.

## Łączenie, promień i kafle (H3)

W etapie C zmierzono S oraz F2 i F3 z każdym kaflem, w 1080p i 2160p, dla r = 3, 6, 9 przy σ = 1, 2, 3. Czas jąder na klatkę (średnia z 1000 klatek, mediana z 3 przebiegów); każda maska identyczna ze wzorcem:

| Rozdzielczość | Promień | S [ms] | Najszybszy F2 [ms] | Najszybszy F3 [ms] | Najwolniejszy F3 [ms] | F3/F2 |
|---|---|---|---|---|---|---|
| 1080p | 3 | 1,163 | 0,939 (32x16) | 0,565 (32x16) | 0,636 (32x8) | 0,60 |
| 1080p | 6 | 1,178 | 0,959 (32x16) | 0,627 (32x16) | 0,785 (32x8) | 0,65 |
| 1080p | 9 | 1,225 | 1,000 (32x16) | 0,737 (32x16) | 0,921 (32x8) | 0,74 |
| 2160p | 3 | 4,573 | 3,559 (32x16) | 2,082 (32x16) | 2,391 (32x8) | 0,58 |
| 2160p | 6 | 4,635 | 3,645 (32x16) | 2,318 (32x16) | 2,977 (32x8) | 0,64 |
| 2160p | 9 | 4,766 | 3,792 (32x16) | 2,746 (32x16) | 3,533 (32x8) | 0,72 |

Pełna tabela z każdym kaflem i P95 znajduje się w pliku [`tables.md`](../results/experiments/tables.md).

**H3 – F3 może przegrywać z F2 przy większym promieniu lub źle dobranym kaflu: nie zaobserwowano w zmierzonym zakresie, ale trend wskazuje w tę stronę.** F3 wygrał we wszystkich 24 kombinacjach rozdzielczości, promienia i kafla. Jego przewaga maleje jednak wraz z promieniem: w 2160p od r = 3 do r = 9 jądra najlepszego F3 wydłużają się o 32 %, a najlepszego F2 o 7 %, ponieważ F3 wczytuje i rozmywa poziomo margines r + 1 pikseli wokół każdego kafla, podczas gdy F2 bierze rozmycie poziome jeden raz z pamięci globalnej. Z najgorszym kaflem 32×8 F3 jest w 2160p przy r = 9 szybszy od F2 tylko o 7 % (3,53 wobec 3,79 ms). Przedłużenie zmierzonych trendów liniami prostymi daje przewagę F2 nad F3 z kaflem 32×8 od około r = 11, a z kaflem 32×16 F3 pozostałby szybszy aż do największego promienia dopuszczonego przez kontrakt, r = 15; jest to ekstrapolacja, a nie pomiar, a wzrost F3 jest szybszy niż liniowy. Najszybszym kaflem był we wszystkich przypadkach 32×16, zarówno dla F2, jak i F3, więc ustawienie domyślne jest właściwe dla tej karty.

![Czas jąder w zależności od promienia](figures/fusion_radius.png)

*Czas jąder na klatkę w zależności od promienia rozmycia, `crowd_run`, maksymalne tempo, 1 slot: S, najszybszy kafel F2 oraz najszybszy i najwolniejszy kafel F3.*

## Nakładanie transferów z obliczeniami (H4)

W etapie D uruchomiono wariant S z 1, 2 i 3 slotami w 1080p i 2160p, przy maksymalnym tempie (5 przebiegów) oraz z kamerą 30 i 60 Hz (3 przebiegi). *Opóźnienie liczone od chwili, gdy klatka jest dostępna, przy kamerze od chwili jej dostarczenia przez kamerę, do stwierdzenia gotowej maski przez hosta; czekanie w kolejce to czas od dostępności klatki do rozpoczęcia jej wysyłania na GPU.*

| Rozdzielczość | Napływ klatek | Sloty | FPS przepustowości | P50 [ms] | P95 [ms] | Maks. [ms] | P95 czekania w kolejce [ms] | Spóźnione klatki | Błędne klatki |
|---|---|---|---|---|---|---|---|---|---|
| 1080p | maks. | 1 | 546 | 1,596 | 1,690 | 2,414 | 0,000 | 0 | 0 |
| 1080p | maks. | 2 | 774 | 2,356 | 2,416 | 3,122 | 0,000 | 0 | 0 |
| 1080p | maks. | 3 | 769 | 3,081 | 4,657 | 5,211 | 0,000 | 0 | 0 |
| 1080p | 30 Hz | 1 | – | 1,950 | 2,307 | 2,822 | 0,296 | 0 | 0 |
| 1080p | 30 Hz | 2 | – | 1,940 | 2,252 | 3,023 | 0,304 | 0 | 0 |
| 1080p | 30 Hz | 3 | – | 1,983 | 2,299 | 2,786 | 0,321 | 0 | 0 |
| 1080p | 60 Hz | 1 | – | 1,959 | 2,289 | 3,031 | 0,260 | 0 | 0 |
| 1080p | 60 Hz | 2 | – | 1,949 | 2,256 | 2,763 | 0,290 | 0 | 0 |
| 1080p | 60 Hz | 3 | – | 1,949 | 2,260 | 2,797 | 0,284 | 0 | 0 |
| 2160p | maks. | 1 | 142 | 6,013 | 6,150 | 6,746 | 0,000 | 0 | 0 |
| 2160p | maks. | 2 | 198 | 9,105 | 9,475 | 9,908 | 0,000 | 0 | 0 |
| 2160p | maks. | 3 | 196 | 11,032 | 18,264 | 18,642 | 0,000 | 0 | 0 |
| 2160p | 30 Hz | 1 | – | 6,719 | 7,229 | 7,941 | 0,967 | 0 | 0 |
| 2160p | 30 Hz | 2 | – | 6,710 | 7,173 | 7,813 | 0,902 | 0 | 0 |
| 2160p | 30 Hz | 3 | – | 6,750 | 7,217 | 8,323 | 0,907 | 0 | 0 |
| 2160p | 60 Hz | 1 | – | 6,643 | 7,049 | 7,727 | 0,735 | 0 | 0 |
| 2160p | 60 Hz | 2 | – | 6,659 | 6,941 | 7,888 | 0,745 | 0 | 0 |
| 2160p | 60 Hz | 3 | – | 6,669 | 7,034 | 7,650 | 0,715 | 0 | 0 |

**H4 – dwa sloty zwiększają FPS, a ich wpływ na P95 zależy od napływu klatek: potwierdzona.** Przy maksymalnym tempie dwa sloty zwiększają przepustowość o 42 % w 1080p (774 wobec 546 klatek na sekundę) i o 39 % w 2160p, ponieważ wysyłanie jednej klatki odbywa się w trakcie pracy jąder dla drugiej. Trzeci slot nic nie dodaje: ta karta zgłasza pod WSL jeden silnik kopiujący, więc wysyłanie i pobieranie prawdopodobnie nie mogą się na siebie nakładać. Ceną jest opóźnienie: każda klatka czeka teraz za jądrami poprzedniej, a P95 rośnie z 1,69 do 2,42 ms przy dwóch slotach i do 4,66 ms przy trzech. Przy kamerze 30 lub 60 Hz klatka przychodzi co 33,3 lub 16,7 ms, czyli rzadziej, niż trwa jej przetworzenie, więc drugi slot nigdy nie dostaje klatki do nałożenia: P95 zmienia się najwyżej o 2,4 %, co mieści się w rozrzucie przebiegów, a żadna klatka się nie spóźniła. Nakładanie opłaca się więc tylko wtedy, gdy klatki przychodzą szybciej, niż jeden slot je przetwarza, na przykład strumień 2160p powyżej 140 Hz albo wsad nagranych klatek.

![FPS i P95 w zależności od liczby slotów](figures/slots.png)

*Przepustowość przy maksymalnym tempie i P95 opóźnienia maski w zależności od liczby slotów, wariant S, `crowd_run`.*

## Opóźnienie w czasie

![Rozkład opóźnienia](figures/latency_distribution.png)

*Dystrybuanta opóźnienia maski (udział klatek z opóźnieniem nie większym niż dane, skala logarytmiczna), 1080p, `crowd_run`, maksymalne tempo, pierwszy z 5 przebiegów każdego silnika, 1000 mierzonych klatek; linia S leży pod F1.*

Rozkłady wariantów GPU i silnika sekwencyjnego są wąskie: P95 jest najwyżej o około 5 % wyższe od mediany. OpenMP ma długi ogon, P95 o 24 % wyższe od mediany w 1080p. Jego 12 wątków dzieli 6 rdzeni z resztą systemu, a jeden opóźniony wątek opóźnia całą klatkę na najbliższej barierze, co jest prawdopodobną przyczyną.

![Opóźnienie każdej klatki](figures/frame_times.png)

*Opóźnienie każdej klatki w kolejności przetwarzania (skala logarytmiczna) dla seq, OpenMP, S i F3, 1080p, `crowd_run`, maksymalne tempo, pierwszy przebieg; szare pole to rozgrzewka.*

Pierwsze klatki są wolniejsze dla silników równoległych: CUDA S potrzebuje na pierwszą klatkę 3,3 ms zamiast 1,6 ms, a F3 2,5 zamiast 1,0, prawdopodobnie dlatego, że CUDA wczytuje jądro przy jego pierwszym uruchomieniu, a OpenMP potrzebuje około 100 klatek, zanim jego wątki się ustabilizują (silnik sekwencyjny nie ma takiego startu), co uzasadnia 100 klatek rozgrzewki. Pojedyncze skoki do 2–4 ms w wariantach GPU pochodzą głównie spoza jąder: w 4 z 5 największych skoków S i we wszystkich 5 skokach F3 jądra trwały tyle co zwykle.

## Cały program i koszty pomocnicze

W etapie F uruchomiono cały program na pliku wideo: dekodowanie, silnik, zapis plików masek i kodowanie filmu z nakładką kodekiem libx264, z czasem liczonym od otwarcia wejścia do zamknięcia wyjścia. *Udział faz w czasie całego potoku, `crowd_run`, mediana z 3 przebiegów po 250 klatek filmu:*

| Scena | Rozdzielczość | Silnik | FPS potoku | Dekodowanie % | Silnik % | Maski % | Film z nakładką % | Inne % |
|---|---|---|---|---|---|---|---|---|
| crowd_run | 480p | cuda F1 | 123,2 | 51 | 17 | 4 | 28 | 1 |
| crowd_run | 480p | cuda F2 | 123,4 | 51 | 16 | 3 | 29 | 1 |
| crowd_run | 480p | cuda F3 | 124,0 | 51 | 16 | 4 | 29 | 1 |
| crowd_run | 480p | cuda R | 109,5 | 48 | 21 | 3 | 27 | 1 |
| crowd_run | 480p | cuda S | 122,3 | 51 | 17 | 4 | 29 | 0 |
| crowd_run | 480p | omp | 50,9 | 22 | 62 | 2 | 14 | 0 |
| crowd_run | 480p | seq | 71,5 | 28 | 53 | 2 | 17 | 0 |
| crowd_run | 720p | cuda F1 | 49,3 | 56 | 10 | 4 | 29 | 0 |
| crowd_run | 720p | cuda F2 | 50,2 | 57 | 10 | 4 | 29 | 0 |
| crowd_run | 720p | cuda F3 | 50,2 | 57 | 9 | 4 | 30 | 0 |
| crowd_run | 720p | cuda R | 46,8 | 53 | 16 | 4 | 27 | 0 |
| crowd_run | 720p | cuda S | 49,6 | 57 | 10 | 4 | 29 | 1 |
| crowd_run | 720p | omp | 29,1 | 32 | 46 | 3 | 19 | 0 |
| crowd_run | 720p | seq | 25,1 | 27 | 55 | 2 | 15 | 1 |
| crowd_run | 1080p | cuda F1 | 23,8 | 59 | 7 | 4 | 29 | 0 |
| crowd_run | 1080p | cuda F2 | 24,0 | 60 | 7 | 4 | 29 | 0 |
| crowd_run | 1080p | cuda F3 | 24,2 | 60 | 6 | 4 | 29 | 0 |
| crowd_run | 1080p | cuda R | 22,5 | 56 | 13 | 4 | 27 | 1 |
| crowd_run | 1080p | cuda S | 23,9 | 59 | 7 | 4 | 29 | 1 |
| crowd_run | 1080p | omp | 16,2 | 39 | 37 | 4 | 20 | 0 |
| crowd_run | 1080p | seq | 11,4 | 27 | 57 | 2 | 14 | 0 |
| crowd_run | 2160p | cuda F1 | 5,6 | 65 | 5 | 5 | 26 | 0 |
| crowd_run | 2160p | cuda F2 | 5,7 | 65 | 4 | 5 | 26 | 0 |
| crowd_run | 2160p | cuda F3 | 5,7 | 65 | 3 | 5 | 26 | 0 |
| crowd_run | 2160p | cuda R | 5,4 | 61 | 10 | 5 | 24 | 0 |
| crowd_run | 2160p | cuda S | 5,6 | 65 | 5 | 5 | 26 | 0 |
| crowd_run | 2160p | omp | 4,5 | 51 | 25 | 4 | 20 | 0 |
| crowd_run | 2160p | seq | 2,7 | 31 | 55 | 2 | 12 | 0 |

![Fazy całego programu](figures/pipeline_phases.png)

*Czas na klatkę każdej fazy całego programu, `crowd_run`, 1080p i 2160p. Faza silnika w wariantach GPU obejmuje utworzenie kontekstu CUDA przy pierwszej klatce.*

Przy każdym wariancie GPU silnik zajmuje tylko 3–21 % czasu, a o FPS decydują dekodowanie (48–65 %) i kodowanie filmu z nakładką (24–30 %), więc warianty GPU inne niż R różnią się o mniej niż 2 %. Cały program osiąga około 24 klatek na sekundę w 1080p i 5,7 w 2160p, dużo mniej niż 820 i 221 klatek na sekundę samego wariantu F3. Dalsze przyspieszanie filtrów nie pomogłoby temu programowi; pomógłby sprzętowy dekoder i koder wideo (NVDEC i NVENC) albo obraz pobierany bezpośrednio z kamery.

OpenMP jest w całym programie wolniejszy, niż sugeruje jego FPS obliczeń, a w 480p nawet wolniejszy od silnika sekwencyjnego (51 wobec 72 klatek na sekundę). Jego 12 wątków prawdopodobnie rywalizuje z wątkami dekodera i kodera FFmpeg o te same 6 rdzeni; nie zmierzono tego osobno. Od 720p, gdzie filtrowanie klatki trwa dłużej, OpenMP znów zyskuje (16,2 wobec 11,4 klatek na sekundę w 1080p).

## Wsad MPI (H5)

W etapie E podzielono wsad 250 klatek sceny `crowd_run` w 1080p między procesy, z których każdy liczy swoje klatki silnikiem sekwencyjnym, po jednym procesie na rdzeń fizyczny. *Czas wsadu to czas najwolniejszego procesu (`MPI_Reduce` z `MPI_MAX`) i obejmuje odczyt klatek i zapis masek; mediana z 5 przebiegów, maski identyczne ze wzorcem w każdym przebiegu.*

| Procesy | Węzły | Klatki | Czas wsadu [s] | FPS | Przyspieszenie | Efektywność | Maski identyczne |
|---|---|---|---|---|---|---|---|
| 1 | 1 | 250 | 12,790 | 19,5 | 1,00 | 1,00 | tak |
| 2 | 1 | 250 | 6,722 | 37,2 | 1,90 | 0,95 | tak |
| 3 | 1 | 250 | 4,629 | 54,0 | 2,76 | 0,92 | tak |
| 4 | 1 | 250 | 3,597 | 69,5 | 3,56 | 0,89 | tak |
| 6 | 1 | 250 | 2,719 | 91,9 | 4,70 | 0,78 | tak |

![Przyspieszenie MPI](figures/mpi_speedup.png)

*Przyspieszenie wsadu w zależności od liczby procesów, wsad 250 klatek 1080p, jeden węzeł.*

**H5 – MPI przyspiesza wsad do granicy narzuconej przez CPU, odczyt, zapis lub komunikację: potwierdzona.** Przyspieszenie rośnie prawie liniowo do 3,56 przy 4 procesach (efektywność 0,89) i osiąga 4,70 przy 6, gdzie efektywność spada poniżej 0,8. Przy jednym procesie na rdzeń fizyczny procesy dzielą pamięć podręczną L3, przepustowość pamięci i budżet mocy procesora, którego zegar spada, gdy pracują wszystkie rdzenie; są to prawdopodobne ograniczenia. Komunikacji, odczytu klatek i zapisu masek nie mierzono osobno; odczyt odbywa się z pamięci podręcznej systemu, którą skrypt wypełnia przed każdym przebiegiem. Komunikacja to jedno rozesłanie wag i jedna redukcja czasów. MPI skraca wsad, a nie opóźnienie klatki: każda klatka jest nadal liczona silnikiem sekwencyjnym w około 50 ms.

## Sceny

Treść obrazu nie zmienia czasów: P95 silnika sekwencyjnego i F3 różni się między trzema scenami najwyżej o około 3 %. Pozostałe sceny zmierzono raz, więc pojedyncze przebiegi różnią się bardziej, do 14 % dla S w 480p, a OpenMP waha się bardziej między przebiegami niż między scenami. *P95 opóźnienia maski [ms], maksymalne tempo, 1 slot, σ = 1, r = 3, T = 100; `crowd_run` mediana z 5 przebiegów, pozostałe sceny jeden przebieg.*

| Scena | Rozdzielczość | seq P95 | omp P95 | CUDA S P95 | CUDA F3 P95 |
|---|---|---|---|---|---|
| crowd_run | 480p | 7,856 | 1,896 | 0,365 | 0,264 |
| crowd_run | 720p | 22,825 | 5,535 | 0,803 | 0,533 |
| crowd_run | 1080p | 50,618 | 12,526 | 1,680 | 1,042 |
| crowd_run | 2160p | 199,968 | 50,152 | 6,195 | 3,648 |
| old_town_cross | 480p | 7,980 | 2,884 | 0,370 | 0,267 |
| old_town_cross | 720p | 23,273 | 5,283 | 0,806 | 0,542 |
| old_town_cross | 1080p | 50,819 | 14,245 | 1,635 | 1,065 |
| old_town_cross | 2160p | 199,497 | 47,852 | 6,123 | 3,706 |
| own | 480p | 7,929 | 1,837 | 0,415 | 0,261 |
| own | 720p | 22,792 | 6,753 | 0,804 | 0,533 |
| own | 1080p | 50,723 | 11,854 | 1,610 | 1,075 |
| own | 2160p | 201,570 | 46,676 | 6,093 | 3,607 |

## Wnioski

Na tym stanowisku, karcie RTX 4060 z zablokowanymi zegarami obok 6-rdzeniowego procesora Ryzen 5 8400F, oraz dla σ = 1, r = 3, T = 100 na scenach naturalnych przy maksymalnym tempie, o ile nie podano inaczej:

- Wszystkie sposoby wykonania potoku dają te same maski, a każda z poniższych zmian sposobu wykonania obniża P95 przy identycznym wyniku.
- OpenMP na 12 wątkach obniża P95 około 4 razy względem jednego rdzenia w każdej rozdzielczości od 480p do 2160p (w 1080p 12,5 wobec 50,6 ms).
- GPU w wariantach S–F3 obniża P95 20–55 razy względem jednego rdzenia i 5–14 razy względem OpenMP; wariant R tylko 8–13 razy i 2–3 razy.
- Trzymanie danych na GPU obniża P95 2,4–2,5 razy względem kopiowania każdego obrazu pośredniego (wariant S wobec R) w każdej rozdzielczości od 480p do 2160p.
- Łączenie etapów opłaca się, gdy usuwa odczyt z pamięci globalnej: F2 obniża P95 o 11–16 %, a F3 o 28–41 % względem S (w 2160p przy r = 3: S 6,20 ms, F2 5,19 ms, F3 3,65 ms). Połączenie samego Sobela z progowaniem (F1) obniża P95 o 0–3 %.
- F3 pozostaje najszybszym wariantem do promienia 9 z każdym z czterech kafli, ale jego przewaga maleje wraz z promieniem, a z kaflem 32×8 w 2160p przy r = 9 wynosi już tylko 7 % względem F2.
- Dwa sloty zwiększają przepustowość przy maksymalnym tempie o około 40 %, ale podnoszą też P95 o 43–54 %, a przy kamerze 30 lub 60 Hz niczego nie zmieniają; trzeci slot przy jednym silniku kopiującym nic nie dodaje.
- Cały program jest ograniczony przez dekodowanie i kodowanie wideo na CPU: każdy wariant GPU daje około 24 klatek na sekundę w 1080p, więc wybór wariantu połączonego nie ma tam znaczenia.
- MPI przyspiesza wsad 250 klatek 1080p 4,7 razy przy 6 procesach na jednym węźle (efektywność 0,78), ale nie skraca opóźnienia klatki.
- Tryb zasilania GPU ma takie znaczenie jak wybór wariantu: w trybie domyślnym te same jądra trwały w małych rozdzielczościach do 8 razy dłużej, więc rzeczywista aplikacja musi utrzymywać zegary GPU albo liczyć się z dłuższymi opóźnieniami niż zmierzone tutaj.

## Odtworzenie wyników

Skrypt `scripts/reproduce.sh` przygotowuje dane, uruchamia walidację (etap A razem z `ctest`), serię pomiarów (etapy B–E) i demonstrację nakładki (etap F, którego filmy zostają w `out/demo`), sprawdza hipotezy oraz tworzy wykresy i tabele. Kroki można też uruchomić osobno:

```sh
OWN_VIDEO=nagranie.mp4 scripts/prepare_data.sh           # data/experiments, około 15 GB
OUT=results/<przebieg> scripts/run_experiments.sh        # około 3 godzin na tym stanowisku
python3 tools/hypotheses.py results/<przebieg>           # hypotheses.csv
python3 tools/report.py results/<przebieg> report        # wykresy i tables.md
```

Skrypty wymagają skonfigurowanej kompilacji i nie blokują zegarów GPU, ponieważ wymaga to uprawnień administratora w Windows. Zegary należy zablokować przed przebiegiem (`nvidia-smi -lgc 2400,2400` i `nvidia-smi -lmc 8501,8501`), a po nim przywrócić poleceniami `nvidia-smi -rgc` i `nvidia-smi -rmc`. Skrypt `scripts/reproduce.sh` wypisuje stan GPU na początku, a manifest każdego etapu go zapisuje.
