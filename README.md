# Mask R-CNN CPU: nowa paczka do Cloud Build

Uzyj dolaczonego PDF. Wgraj ten ZIP bez rozpakowania do prywatnego Cloud Storage.
W `build-request.json` jest tresc zadania budowy. Otworz ten plik lokalnie w edytorze tekstu i podmien wartosci zgodnie z PDF. Nie wgrywaj go osobno do bucketa.
Po zbudowaniu uzyj URI z Artifact Registry w konsoli Agent Platform jako Custom container.
`--limit=1 --epochs=1` wykonuje jeden krok tej samej sieci. `--limit=20 --epochs=1` czyta 20 roznych oznaczonych zdjec i wykonuje 20 krokow. `--check-only` odczytuje obrazy i tworzy maski, ale nie trenuje i nic nie zapisuje. `--coco-only` nie potrzebuje zdjec ani bibliotek ML. Kazda probe treningowa kieruj do nowego prefiksu --out. Jeden worker CPU, bez klastra ani endpointu. Model inicjalizowany losowo; brak walidacji i wag startowych. Nie jest to model produkcyjny.
