# Komendy lokalnego pilota na Windows

Wszystkie poniższe polecenia są przygotowane dla PowerShella i folderu:

```text
C:\Users\01006589\Desktop\model
```

Skrypty powinny leżeć bezpośrednio w tym folderze. Dane źródłowe są w `Nowy folder`. Jeśli nazywa się inaczej, zmień wartość `$source` w kroku 3.

## 1. Otwórz PowerShell w folderze projektu

```powershell
cd "C:\Users\01006589\Desktop\model"
```

## 2. Sprawdź Pythona i przygotuj środowisko

Jeśli Python 3.11 jest zainstalowany, pierwsza komenda pokaże jego wersję. Środowisko `venv` utwórz tylko raz. Jeśli już istnieje i prompt pokazuje `(venv)`, przejdź do kontroli pakietów.

```powershell
py -3.11 --version
py -3.11 -m venv venv
```

Zainstaluj pakiety. Jeśli instalacja już się udała, pomiń te trzy komendy.

```powershell
.\venv\Scripts\python.exe -m pip install --upgrade pip
.\venv\Scripts\python.exe -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.9.1 torchvision==0.24.1
.\venv\Scripts\python.exe -m pip install -r .\requirements-local.txt
```

## 3. Przekonwertuj zdjęcia i etykiety do COCO

Ważne: `$source` wskazuje folder z oryginalnymi danymi. `$data` wskazuje osobny folder na wynik. Nie ustawiaj obu zmiennych na ten sam folder.

```powershell
$source = "C:\Users\01006589\Desktop\model\Nowy folder"
$data = "C:\Users\01006589\Desktop\model\_coco_LWP_8_20"
```

Uruchom konwersję jako osobną komendę:

```powershell
.\venv\Scripts\python.exe .\prepare_local_dataset.py --source $source --out $data --class-name "LWP_8_20"
```

Po zakończeniu konwersji wyświetl raport osobną komendą:

```powershell
Get-Content (Join-Path $data "conversion_report.json")
```

W raporcie sprawdź, czy `target_instances` jest większe od zera oraz czy `labels_seen` zawiera nazwy klas z etykiet. Jeśli konwersja zgłosi, że folder wynikowy nie jest pusty, ustaw nową ścieżkę w `$data` i ponów konwersję.

## 4. Sprawdź plik COCO

```powershell
$coco = Join-Path $data "annotations.json"
.\venv\Scripts\python.exe .\train_local.py --coco $coco --images $data --coco-only
```

## 5. Sprawdź kafelki bez treningu

```powershell
$check = "C:\Users\01006589\Desktop\model\pilot-check"
.\venv\Scripts\python.exe .\train_local.py --coco $coco --images $data --limit 1 --max-tiles 8 --orientation raw --check-only --out $check
```

Otwórz kafelki i sprawdź, czy widać izolatory oraz prawidłowe poligony:

```powershell
explorer (Join-Path $check "dataset\train\images")
```

## 6. Uruchom krótki trening na CPU

Każdy kolejny eksperyment zapisuj w nowym folderze `--out`.

```powershell
$run = "C:\Users\01006589\Desktop\model\pilot-run-01"
.\venv\Scripts\python.exe .\train_local.py --coco $coco --images $data --limit 2 --background-images 1 --max-tiles 8 --tile-size 512 --overlap 128 --resolution 384 --orientation raw --epochs 1 --threads 4 --out $run
```

To jest krótki test działania. Na CPU i 8 GB RAM trening może trwać długo. Przy mniej niż 5 zdjęciach te same zdjęcia mogą trafić do treningu i walidacji, więc wynik walidacji nie ocenia jakości na nowych zdjęciach.

## 7. Pełniejszy trening na całym zbiorze

Uruchom dopiero po konwersji COCO i po tym, jak krótki test potwierdzi, że przygotowanie kafelków działa. `--limit 100000` obejmie wszystkie zdjęcia (limit jest większy niż typowy zbiór). `--epochs 10` oznacza 10 przebiegów treningu. Przy 8 GB RAM nie ustawiaj `--max-tiles 0`, bo oznacza brak limitu dodatnich kafelków na każde zdjęcie.

Użyj nowego folderu wynikowego dla tego przebiegu:

```powershell
$run = "C:\Users\01006589\Desktop\model\pilot-run-full-01"
.\venv\Scripts\python.exe .\train_local.py --coco $coco --images $data --limit 100000 --background-images 5 --max-tiles 16 --tile-size 512 --overlap 128 --resolution 384 --orientation raw --epochs 10 --threads 4 --out $run
```

To może działać wiele godzin na CPU. Jeśli komputer zacznie brakować pamięci albo będzie zbyt wolny, przerwij `Ctrl+C` i uruchom nowy przebieg z mniejszym `--max-tiles` lub `--epochs`. Wyniki będą w `$run\model`.

## 8. Zapisz podglądy masek

Po udanym treningu:

```powershell
$tiles = Join-Path $run "dataset\valid\images"
$weights = Join-Path $run "model\checkpoint_best_total.pth"
$classes = Join-Path $run "classes.json"
$predictions = Join-Path $run "predictions"
```

```powershell
.\venv\Scripts\python.exe .\predict_local.py --weights $weights --tiles $tiles --classes $classes --out $predictions --resolution 384 --threshold 0.25 --limit 12
explorer $predictions
```

Zielone linie pokazują przewidziany obrys maski, prostokąt pokazuje bbox, a etykieta nazwę klasy i pewność predykcji.
