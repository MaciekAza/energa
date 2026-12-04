# Lokalny pilot segmentacji instancji na CPU

## Cel

`train_local.py` przygotowuje kafelki ze zdjęć COCO z poligonami, a następnie dostraja RF-DETR-Seg Nano na CPU. Dla zdjęć 11664 × 8750 px trening nie skaluje całego kadru do 640 px: domyślnie tworzy kafelki 512 × 512 px z zakładką 128 px i pomija bardzo małe fragmenty masek.

To lokalny test przepływu i jakości masek. Wagi modelu COCO są pobierane przy pierwszym uruchomieniu, więc komputer potrzebuje internetu. Trening jest powolny na CPU i 8 GB RAM; zacznij od 1–2 zdjęć oraz jednego epoch. Metryki z pilota nie są oceną jakości, bo przy małym zbiorze zdjęcia treningowe są ponownie użyte jako walidacyjne.

## Instalacja w Windows PowerShell

Zainstaluj Python 3.11, otwórz PowerShell w folderze `local_test_package` (tam, gdzie znajdują się te pliki) i wykonaj:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.9.1 torchvision==0.24.1
python -m pip install -r requirements-local.txt
```

Jeśli PowerShell blokuje aktywację środowiska, uruchamiaj Python bez aktywacji przez `.\.venv\Scripts\python.exe`.

RF-DETR publikuje uniwersalny pakiet Python, ale repozytorium nie wymienia Windows w klasyfikatorach systemów. Jeśli instalacja `rfdetr[train]` na Windows kończy się błędem zależności, uruchom te same polecenia w Ubuntu przez WSL2; dyski Windows są tam dostępne pod `/mnt/c/` i `/mnt/d/`.

## Przygotowanie danych

Najpierw połącz zagnieżdżone foldery zdjęć i etykiet w jeden zbiór COCO. Skrypt `prepare_local_dataset.py` obsługuje natywne pliki X-AnyLabeling z tablicą `shapes` oraz eksporty COCO z tablicami `images`, `categories` i `annotations`. Rekurencyjnie skanuje wszystkie podfoldery, kopiuje zdjęcia do `images/`, filtruje jedną klasę i pomija dokładne duplikaty plików. Domyślne dopasowanie `LWP_8_20` akceptuje też etykiety, których nazwa zawiera ten tekst.

```powershell
python prepare_local_dataset.py --source "D:\dane\New Folder" --out "D:\dane\coco_LWP_8_20" --class-name "LWP_8_20"
```

Sprawdź `coco_LWP_8_20\conversion_report.json`: `target_instances` musi być większe od zera, a `labels_seen` powinno pokazywać rzeczywiste nazwy z plików. Skrypt zapisuje COCO w `coco_LWP_8_20\annotations.json`; wszystkie zdjęcia, również bez adnotacji, zapisuje w `coco_LWP_8_20\images`.

Najpierw sprawdź sam JSON:

```powershell
python train_local.py --coco "D:\dane\coco_LWP_8_20\annotations.json" --images "D:\dane\coco_LWP_8_20" --coco-only
```

Następnie sprawdź odczyt zdjęć i przygotowanie kafelków bez trenowania:

```powershell
python train_local.py --coco "D:\dane\coco_LWP_8_20\annotations.json" --images "D:\dane\coco_LWP_8_20" --limit 1 --max-tiles 8 --orientation raw --check-only --out "D:\dane\pilot-check"
```

Otwórz kilka plików w `pilot-check\dataset\train\images` i sprawdź, czy obiekty oraz poligony są zachowane. JSON-y kafelków są w katalogach `train` i `valid`.

## Krótki trening CPU

```powershell
python train_local.py --coco "D:\dane\coco_LWP_8_20\annotations.json" --images "D:\dane\coco_LWP_8_20" --limit 2 --background-images 1 --max-tiles 8 --tile-size 512 --overlap 128 --resolution 384 --orientation raw --epochs 1 --threads 4 --out "D:\dane\pilot-run-01"
```

Wyniki znajdziesz w `pilot-run-01\model`; przygotowane kafelki pozostają w `pilot-run-01\dataset`. Każdy eksperyment zapisuj w nowym katalogu `--out`.

### Parametry do zwiększania stopniowo

- `--limit`: liczba oryginalnych zdjęć; najpierw 1–2.
- `--max-tiles`: limit dodatnich kafelków z każdego zdjęcia; najpierw 8, potem 16 lub 32.
- `--background-images`: dodatkowe zdjęcia bez poligonów włączone jako tło; na początek 0–1.
- `--tile-size`: domyślnie 512. Większy kafelek zużywa więcej RAM.
- `--resolution`: domyślnie 384, obsługiwane przez wariant Nano.
- `--threads`: ustaw zgodnie z liczbą rdzeni CPU; przy 8 GB RAM nie zwiększaj bez potrzeby.
- `--orientation`: domyślnie `raw`, zgodnie z wymiarami źródłowych zdjęć i COCO po konwersji. Ustaw `exif` tylko wtedy, gdy współrzędne COCO odnoszą się do zdjęcia po obrocie EXIF.

## Ważne ograniczenia pilota

- Próbka poniżej 5 zdjęć używa tych samych obrazów do treningu i walidacji, więc metryki walidacyjne nie są niezależne.
- Przed właściwą oceną podziel dane po słupie/przelocie, a dopiero później twórz kafelki. Nie dziel podobnych ujęć tego samego obiektu losowo między trening i walidację.
- Model wykrywa tylko klasy, które ma w adnotacjach. Kategorie `_background_` i `background` są pomijane.
- Jeśli słupy mają być wykrywane jako osobna klasa, muszą mieć własne poligony w COCO.
- To szkoleniowy pilot na CPU, nie gotowy system produkcyjny. Licencja RF-DETR-Seg: Apache 2.0; zachowaj wymagane informacje licencyjne przy dystrybucji.

## Podgląd wykryć

Po treningu wyrenderuj maski na kafelkach walidacyjnych:

```powershell
python predict_local.py --weights "D:\dane\pilot-run-01\model\checkpoint_best_total.pth" --tiles "D:\dane\pilot-run-01\dataset\valid\images" --classes "D:\dane\pilot-run-01\classes.json" --out "D:\dane\pilot-run-01\predictions" --resolution 384 --threshold 0.25 --limit 12
```

Zielone linie pokazują przewidziany obrys maski, prostokąt pokazuje bbox, a etykieta — klasę i confidence. Przy pilocie z tymi samymi zdjęciami treningowymi i walidacyjnymi podgląd pokazuje wyuczenie próbek treningowych, nie generalizację na nowe słupy.
