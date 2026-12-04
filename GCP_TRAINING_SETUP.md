# GCP: budowa obrazu i trening Mask R-CNN CPU

Ta paczka realizuje pilota? opisany w `instrukcja_dla_studentow_gcp_maskrcnn.md.pdf`. Trenuje na poligonach COCO, na CPU, przez Cloud Build i Vertex AI Custom Job. Nie wymaga `gcloud` ani Cloud Shell.

## Wa?ne ograniczenie

To pilot przep?ywu, nie model produkcyjny. Trener u?ywa losowej inicjalizacji, zmniejsza ca?y kadr do 640 px, nie liczy walidacyjnego mAP i obs?uguje maksymalnie 100 zdj?? oraz 10 epok. Dla ma?ych izolator?w ze zdj?? 102 MP skalowanie ca?ego kadru mo?e zgubi? obiekty. Traktuj wynik jako sprawdzenie, czy GCP czyta COCO, wykonuje krok treningu i zapisuje artefakty. Metryki z lokalnego RF-DETR nie s? por?wnywalne z tym pilotem.

## Dane

U?yj folderu `I/` z bucketa danych:

- COCO: `gs://images_prj-d-fotodron-02-7f169c/I/annotations/coco_instance_segmentation.json`
- obrazy: `gs://images_prj-d-fotodron-02-7f169c/I/images/`

COCO powinno zawiera? kategorie `LPG_60_5`, `LWP_8_20`, `LWP_8_24` (nazwy dok?adnie takie jak w adnotacjach). Skrypt pomija `_background_`, pozosta?e kategorie mapuje na indeksy modelu. Log `COCO_OK` pokazuje klasy obecne w wybranych zdj?ciach. Je?li nie pokazuje wszystkich trzech, nie przechod? dalej z tym zestawem/limitem.

## 1. Spakuj kod p?asko

U?yj pliku `maskrcnn_cpu_pilot_ready.zip` z tego repozytorium. W archiwum `train.py`, `Dockerfile`, `.dockerignore`, `build-request.json` i `README.md` le?? bezpo?rednio w katalogu g??wnym. Nie pakuj folderu nadrz?dnego.

Wgraj ZIP przez przegl?dark? do bucketa kodu:

`gs://images_code_prj-d-fotodron-02-7f169c/maskrcnn_cpu_pilot_ready.zip`

## 2. Zbuduj obraz w Cloud Build (przegl?darka)

1. Otw?rz Google Cloud Console w projekcie `prj-d-fotodron-02-7f169c`.
2. Otw?rz **Cloud Build ? APIs Explorer ? projects.locations.builds.create** i wybierz **Try this method**.
3. Ustaw `parent` na `projects/prj-d-fotodron-02-7f169c/locations/europe-central2`.
4. W body ??dania wklej zawarto?? `build-request.json`. Sprawd?, ?e `source.storageSource.bucket` to `images_code_prj-d-fotodron-02-7f169c`, a `object` to `maskrcnn_cpu_pilot_ready.zip`.
5. U?yj Google OAuth 2.0 i kliknij **Execute**. Po sukcesie sprawd? obraz w Artifact Registry pod URI z `build-request.json`.

Je?li budowanie zg?osi brak uprawnie?, administrator musi nada? kontu Cloud Build prawa do odczytu ZIP-a i zapisu obrazu w Artifact Registry. Szczeg??y r?l zale?? od polityk projektu.

## 3. Uruchom pr?bny Custom Job

1. Otw?rz **Vertex AI ? Training ? Custom jobs** w regionie `europe-central2`; wybierz **Train new model ? Continue**.
2. Wybierz **Custom container** i obraz z Artifact Registry wskazany w `build-request.json`.
3. W worker pool wybierz **Deploy to new worker pool**, typ `n1-standard-4`, bez GPU. Ustaw limit czasu zadania (Maximum runtime) na 1 godzin? dla pr?by.
4. W Arguments dodaj po jednej pozycji na argument:

```text
--coco=gs://images_prj-d-fotodron-02-7f169c/I/annotations/coco_instance_segmentation.json
--images=gs://images_prj-d-fotodron-02-7f169c/I/images/
--out=gs://images_prj-d-fotodron-02-7f169c/I/runs/maskrcnn-cpu-smoke-01/
--limit=1
--epochs=1
--orientation=exif
```

5. W ustawieniach kontenera podaj konto treningowe maj?ce odczyt danych i zapis do prefiksu wynik?w. Je?li projekt wymaga CMEK, wybierz klucz wskazany przez administratora projektu.
6. Kliknij **Start training**. W logach oczekuj `COCO_OK`, `TRAINING_STARTED`, `OUTPUT_SAVED`. Artefakty pojawi? si? w podanym `--out`.

## 4. Wi?kszy pilot obejmuj?cy trzy klasy

Po udanym smoke te?cie utw?rz nowy Custom Job, zmie? `--out` na nowy, pusty prefiks i ustaw np.:

```text
--out=gs://images_prj-d-fotodron-02-7f169c/I/runs/maskrcnn-cpu-pilot-20x1/
--limit=20
--epochs=1
```

`--limit` jest ograniczone do 100, a `--epochs` do 10. Dla CPU zwi?kszaj najpierw liczb? zdj??, dopiero potem epoki. Zawsze u?ywaj nowego `--out`. Przed d?u?szym zadaniem sprawd? wycen? i ustaw Maximum runtime; alert bud?etowy nie zatrzymuje automatycznie koszt?w.

## Wyniki i diagnostyka

W `--out` znajd? si? `model.pt`, `training_metrics.json` i `selected_images.json`. Log `COCO_OK` wypisuje nazwy klas rzeczywi?cie obecnych w wybranej pr?bce. `training_metrics.json` zawiera straty treningowe, nie walidacyjne mAP. To, ?e strata spada, nie dowodzi jako?ci na nowych zdj?ciach.
