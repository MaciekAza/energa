# GCP_HANDOFF ? kontynuacja bez wcze?niejszego czatu

Data dokumentu: 2026-12-09. Folder zawiera minimalny pakiet do budowy/treningu oraz skrypt do wycinania kafelk?w inference. Zdj?cia firmowe nie s? do??czone.

## 1. Cel

Rozpoznawa? trzy typy izolator?w na zdj?ciach lotniczych i rysowa? dok?adne maski/poligony, nie tylko bounding boxy. Klasy oczekiwane w COCO folderu `I/`: `LPG_60_5`, `LWP_8_20`, `LWP_8_24`. COCO category `_background_` jest ignorowana. Oznaczenia s? poligonami instancji.

## 2. Dane i buckety

Id projektu: `prj-d-fotodron-02-7f169c`; region: `europe-central2`. Zgodnie z dostarczonym PDF: bucket kodu `images_code_prj-d-fotodron-02-7f169c`; bucket danych `images_prj-d-fotodron-02-7f169c`.

?cie?ki danych u?ywane w poleceniach:

- COCO: `gs://images_prj-d-fotodron-02-7f169c/I/annotations/coco_instance_segmentation.json`
- obrazy: `gs://images_prj-d-fotodron-02-7f169c/I/images/`
- wyniki: nowy pusty prefiks np. `gs://images_prj-d-fotodron-02-7f169c/I/runs/isolator-crops-smoke-01/`

Przed treningiem potwierd? w Cloud Storage, ?e dok?adnie te obiekty istniej?, a `images[].file_name` w COCO wskazuje wzgl?dne ?cie?ki pod folderem `I/images/`. Obrazy maj? oko?o 11664x8750 px (102 MP). Nie wysy?aj ich do GitHub ani do paczki ZIP.

## 3. Co robi kod

`train.py` czyta COCO i mapuje kategorie inne ni? `_background_` na indeksy modelu od 1 (0 oznacza t?o). Wybiera do `--limit` zdj?? ?r?d?owych z adnotacjami, po czym dla ka?dej adnotacji robi jeden crop 640x640, centruj?c obiekt w cropie. Crop zachowuje piksele oryginalnego zdj?cia; nie skaluje ca?ego 102 MP kadru do 640 px. Je?li w cropie widoczne s? inne oznaczone instancje, ich maski oraz klasy tak?e s? przekazywane w celu unikni?cia fa?szywego t?a. Ten sam obiekt mo?e wyst?pi? ponownie w cropie s?siedniej instancji. Puste t?a nie s? u?ywane domy?lnie.

Model to Torchvision Mask R-CNN ResNet-50 FPN. U?ywa wag wst?pnie nauczonych na COCO, a g?owice predykcyjne s? wymieniane na w?a?ciwe dla liczby klas. Trenuje na CPU, po jednym cropie na krok, SGD lr=0.001 momentum=0.9. Docker build pobiera wagi COCO, wi?c wymaga dost?pu do internetu.

W logach `COCO_OK` pokazuje klasy w wybranych zdj?ciach; `CROP_DATA_OK` pokazuje liczb? crop?w i klasy; `TRAINING_STARTED` oznacza pocz?tek uczenia; `OUTPUT_SAVED` potwierdza zapis. Artefakty: `model.pt`, `training_metrics.json`, `selected_images.json`. Metryki to straty treningowe, nie walidacyjny mAP. Skrypt nie ma niezale?nego splitu walidacyjnego, wi?c loss nie m?wi, czy model dzia?a na nowych s?upach.

`tile_images.py` dzieli zdj?cia inference na 640x640 z zak?adk? 128 px i zapisuje `tiles.json` z offsetami. Nie wykonuje predykcji i nie scala masek. Potrzebny b?dzie osobny kod inference oraz odwr?cenie offset?w i scalanie nak?adaj?cych si? wynik?w.

## 4. Problemy/ograniczenia znane przy przekazaniu

1. To pilot; nie oczekuj jako?ci produkcyjnej ani walidacyjnego mAP.
2. Crop-centered trening r??ni si? rozk?adem po?o?enia obiektu od regularnej siatki inference; trzeba obejrze? kafelki i predykcje, a nast?pnie dopasowa? strategi?.
3. Liczba crop?w mo?e by? bardzo du?a. Jeden obraz z setkami poligon?w tworzy setki krok?w na epok?; CPU job mo?e trwa? d?ugo i kosztowa?. Zacznij ma?o, sprawd? log `CROP_DATA_OK`, ustaw Maximum runtime i nowy prefiks wynik?w. Alert bud?etowy 100 USD opisany w instrukcji nie zatrzymuje automatycznie koszt?w.
4. GCP job nie uruchomi si? bez dost?pu Vertex AI service account do odczytu bucketa danych i zapisu do prefiksu `--out`; Cloud Build service account musi czyta? ZIP i publikowa? do Artifact Registry. IAM administratora mo?e by? potrzebny.
5. Wcze?niejszy plik `build-request.json` i obraz `maskrcnn-cpu1:tiles-v4` odnosz? si? do starego tile trenera. U?ywaj wy??cznie `build-request.json` z tego katalogu i obrazu `isolator-crops:valvis-v1`.
6. Nie potwierdzono publikacji zmian na zdalnym GitHubie. ZIP w tym katalogu jest artefaktem lokalnym.
7. Sprawd? licencj? Torchvision i warunki u?ycia wag COCO przed wdro?eniem komercyjnym. Nie zak?adaj, ?e licencja kodu automatycznie rozstrzyga licencj? wag/danych.

## 5. Zawarto?? minimalnego katalogu

- `train.py` ? trening GCP.
- `Dockerfile` ? obraz CPU.
- `.dockerignore` ? kontekst obrazu.
- `build-request.json` ? Cloud Build request.
- `tile_images.py` ? ci?cie zdj?? inference.
- `GCP_HANDOFF.md` ? ten pe?ny opis.
- `isolator_crops_gcp_valneg_v2.zip` ? aktualny p?aski ZIP do uploadu; kod i konfiguracja le?? bez folderu nadrz?dnego.

## 6. Dok?adna procedura GCP

### 6.1 Upload ZIP-a

W konsoli GCP wybierz projekt `prj-d-fotodron-02-7f169c` i otw?rz Cloud Storage bucket `images_code_prj-d-fotodron-02-7f169c`. Wgraj `isolator_crops_gcp_valneg_v2.zip` do g??wnego poziomu bucketa pod ?cie?k? dok?adnie `isolator_crops_gcp_valneg_v2.zip`. Archiwum jest p?askie: `train.py`, `Dockerfile`, `.dockerignore`, `build-request.json`, `tile_images.py` le?? w jego korzeniu.

### 6.2 Build obrazu

1. Otw?rz dokumentacj? metody Cloud Build `projects.locations.builds.create` (API Explorer; to nie jest pozycja w menu Batch).
2. Wybierz **Try it!**; `parent`: `projects/prj-d-fotodron-02-7f169c/locations/europe-central2`; `projectId`: `prj-d-fotodron-02-7f169c`.
3. Wklej `build-request.json` jako Request body. Sprawd? `source.storageSource.bucket/object`. Obraz musi mie? identyczny URI w `steps[0].args` po `-t` oraz w `images`: `europe-central2-docker.pkg.dev/prj-d-fotodron-02-7f169c/dockertest/isolator-crops:valvis-v1`.
4. OAuth 2.0, bez API key, **Execute**. HTTP 200 oznacza przyj?cie requestu, nie gotowy build. Wr?? do Cloud Build > History i czekaj na **SUCCESS**. Build testuje importy i pobiera wag? COCO.

Je?li OAuth poka?e `immediate failed`, spr?buj ponownie, zezw?l na popupy/cookies; je?li po autoryzacji jest 403, potrzebujesz `cloudbuild.builds.create` (zwykle Cloud Build Editor) oraz odpowiednich uprawnie? service account do ZIP-a i Artifact Registry.

### 6.3 Training pipeline / custom training

UI zmienia?a nazwy. Nie wybieraj **Google Cloud Batch > Jobs > Create batch job**. W konsoli wyszukaj **Training pipelines** w Agent Platform/Vertex AI. Kliknij Create; Dataset: **No managed dataset**, metoda: **Custom training (advanced)**; nast?pnie **Train new model** i wpisz nazw?. Wybierz **Custom container**, obraz `europe-central2-docker.pkg.dev/prj-d-fotodron-02-7f169c/dockertest/isolator-crops:valvis-v1`. Zostaw model output pusty, bo skrypt zapisuje do `--out`. Wy??cz hyperparameter tuning.

Compute: region `europe-central2`, nowy worker pool, `n1-standard-4`, bez GPU. Zacznij od kr?tkiego smoke testu; ustaw maximum runtime adekwatny do liczby adnotacji.

Arguments (po jednej warto?ci na wiersz):

```text
--coco=gs://images_prj-d-fotodron-02-7f169c/I/annotations/coco_instance_segmentation.json
--images=gs://images_prj-d-fotodron-02-7f169c/I/images/
--out=gs://images_prj-d-fotodron-02-7f169c/I/runs/isolator-crops-smoke-01/
--limit=3
--epochs=1
--orientation=exif
--tile-size=640
--min-mask-area=32
```

`--limit` liczy zdj?cia ?r?d?owe (maksymalnie 1000), a nie liczb? crop?w; `--epochs` ma zakres 1..10. Wszystkie adnotacje wybranych zdj?? wytwarzaj? cropy. Dlatego nawet 3 zdj?cia mog? wygenerowa? wiele krok?w. Zmie? `--out` na nowy, pusty prefiks dla ka?dego nast?pnego joba.

Wybierz konto treningowe zgodnie z polityk? projektu; musi czyta? `I/` i zapisywa? `--out`. Je?li kreator wymaga CMEK, u?yj klucza przekazanego przez administratora. W instrukcji ?r?d?owej wskazany jest `projects/prj-c-kms-a3887d/locations/europe-central2/keyRings/dev-pl-keyring/cryptoKeys/dev-pl-fotodron-02-vertex-key1`; u?yj go tylko je?li nadal jest wa?ny i masz dost?p. Kliknij Continue a? do Start training.

### 6.4 Wi?kszy trening

Po sprawdzeniu smoke testu wybierz wi?kszy `--limit` (np. 20), potem wi?cej epok. Najpierw obejrzyj logi i zmierz czas jednego joba. `--limit=1000 --epochs=10` nie jest zaleceniem startowym: CPU i liczba crop?w mog? oznacza? bardzo d?ugi/ kosztowny job.

## 7. Plan dalszej pracy

1. Uruchomi? kr?tki job, potwierdzi? `COCO_OK` ma wszystkie trzy klasy oraz `CROP_DATA_OK` dodatni? liczb? crop?w.
2. Zbudowa? lokalny podgl?d crop?w z masek, sprawdzi?, czy poligony i klasy s? poprawnie wyr?wnane (szczeg?lnie EXIF).
3. Wykona? job na reprezentatywnej pr?bce, zebra? czas/crop, memory i logi; wydzieli? osobne zdj?cia/s?upy do walidacji przed dalszym strojem.
4. Doda? metryki walidacyjne instancyjnej segmentacji i split grupowy po s?upie/przelocie, bez podobnych uj?? w train i val.
5. Zaimplementowa? inference: model na kafelkach 640/128 overlap, offset masek do orygina?u, scalanie duplicate predictions z overlapping tiles, zapis overlay i wynik?w COCO/GeoJSON je?li potrzebne.
6. Sprawdzi? licencje oraz IAM z administratorem przed u?yciem komercyjnym.

## 9. Aktualizacja: walidacja i sprawdzone negatywy

Ta sekcja opisuje aktualny `train.py` i zastepuje starsze informacje o braku walidacji oraz artefaktach w sekcjach 3, 6.3 i 7.

Domyslnie `--limit` jest pominiety i trening bierze wszystkie zdjecia z adnotacjami w COCO. Domyslnie uruchamia 10 epok (maksymalna wartosc obslugiwana przez skrypt) i dzieli dane 80/20 na trening i walidacje. Trening wymaga listy recznie sprawdzonych zdjec bez izolatorow. Jesli sa w COCO bez adnotacji, uzyj `--verified-negative-ids` z ID z `images[]`. Jesli nie ma ich w COCO, uzyj `--verified-negative-files` z nazwami lub sciezkami wzglednymi wobec `I/images/`, rozdzielonymi przecinkami. Nie trzeba zmieniac COCO ani dodawac zdjec. Wszystkie wskazane pliki musza istniec. Niepotwierdzone zdjecia bez adnotacji sa pomijane. Wymagane sa co najmniej dwa potwierdzone negatywy, aby oddzielic trening od walidacji.

Przyklad argumentu dla zdjec spoza COCO: `--verified-negative-files=IMG_001.jpg,folder/IMG_002.jpg`. Podzial 80/20 jest deterministyczny (seed 42), na poziomie zrodlowych zdjec. Negatywne kafelki treningowe sa probkowane w proporcji maksymalnie 1 na 3 pozytywne. Walidacja uzywa siatki 640x640 z zakladka 128 px; puste kafelki ze zdjec zawierajacych adnotacje sa pomijane, bo brak adnotacji w ich obszarze nie dowodzi braku izolatora.

Artefakty nowego joba: `model.pt`, `training_metrics.json`, `selected_images.json`, `split_manifest.json`, `validation_metrics.json`, `training_losses.png`, `validation_metrics.png`, `confusion_matrix.png` oraz `validation_examples.png`. Macierz pomylek ma wiersze jako klasy rzeczywiste, kolumny jako klasy przewidziane i dodatkowa klase `background` dla pominietych obiektow oraz falszywych wykryc. Metryki masek liczone sa przy IoU >= 0.5 i progu pewnosci 0.5. Uzyj nowego, pustego prefiksu, np. `gs://images_prj-d-fotodron-02-7f169c/I/runs/isolator-crops-validation-v1/`.

Wybierz obraz `europe-central2-docker.pkg.dev/prj-d-fotodron-02-7f169c/dockertest/isolator-crops:valvis-v1` z aktualnego `build-request.json`. Przyklad argumentow joba:

```text
--coco=gs://images_prj-d-fotodron-02-7f169c/I/annotations/coco_instance_segmentation.json
--images=gs://images_prj-d-fotodron-02-7f169c/I/images/
--out=gs://images_prj-d-fotodron-02-7f169c/I/runs/isolator-crops-validation-v1/
--verified-negative-files=IMG_001.jpg,folder/IMG_002.jpg
--orientation=exif
--tile-size=640
--min-mask-area=32
--validation-fraction=0.2
--seed=42
```

## 10. Podglad walidacji gotowym modelem

Zbuduj obraz `valvis-v1` z powyzszego ZIP-a. Nastepnie uruchom osobny custom training job na tym samym obrazie. W polu arguments dodaj jako pierwsza wartosc `predict-validation`, a pod nia ponizsze argumenty:

```text
predict-validation
--model=gs://images_prj-d-fotodron-02-7f169c/I/runs/isolator-final-3ep-v1/model.pt
--coco=gs://images_prj-d-fotodron-02-7f169c/I/annotations/coco_instance_segmentation.json
--images=gs://images_prj-d-fotodron-02-7f169c/I/images/
--split-manifest=gs://images_prj-d-fotodron-02-7f169c/I/runs/isolator-final-3ep-v1/split_manifest.json
--out=gs://images_prj-d-fotodron-02-7f169c/I/runs/isolator-final-3ep-v1/validation_previews/
--score-threshold=0.65
--batch-size=4
```

Zastap `isolator-final-3ep-v1` prefiksem z ukonczonego treningu. Job zapisze podglady zdjec walidacyjnych w natywnych kafelkach 640x640, z kolorowymi maskami, nazwami klas i wynikiem pewnosci oraz `predictions.json`. Czas kazdego zdjecia i srednia sa w `prediction_timing.json`; sa tez wypisywane jako `PREDICT_IMAGE_DONE` w logu. Nie wykonuje ponownego treningu.

## 11. Porownanie lekkich filtrow kafelkow

Do testu trzech bramek przed Mask R-CNN uzyj `gate_benchmark_10_arguments.txt`. Pierwsza wartosc `gate-benchmark` uruchamia benchmark, a `--max-images=10` wybiera pierwsze 10 zdjec walidacyjnych. MobileNetV3-small, ResNet18 i EfficientNet-B0 ucza sie tylko odpowiedzi, czy natywny kafelek 640x640 moze zawierac izolator. Koncowe maski nadal robi obecny Mask R-CNN na natywnych kafelkach; bramka jedynie zmniejsza liczbe kafelkow przekazywanych do segmentacji.

Wyniki sa w podfolderach nazw modeli, razem z `benchmark_summary.json` i `prediction_timing.json`. Porownaj `candidate_fraction`, czas oraz obrazy w `previews/`. Niski prog `--gate-threshold=0.15` jest celowo konserwatywny. Nie podnos go, dopoki nie sprawdzisz, ze bramka nie odrzuca prawdziwych izolatorow.

## 8. Regu?y higieny danych

Nie commituj prywatnych zdj??, COCO z danymi firmowymi, service account keys ani sekret?w. ZIP zawiera kod i konfiguracj?, nie dane. Ka?dy trening zapisuje do nowego folderu w `I/runs/`; nie nadpisuj wynik?w, kt?re chcesz zachowa?.
