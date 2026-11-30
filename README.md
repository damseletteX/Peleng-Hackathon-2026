# Peleng Hackathon 2026

Мультикамерная система обнаружения грузовика и восстановления его 3D-траектории по видео и калибровкам камер.

## Запуск Docker GUI на Linux

Требуется Linux с графической сессией X11 или XWayland.

Разрешите локальному контейнеру доступ к дисплею:

```bash
xhost +si:localuser:root
```

# Запустите приложение:

```bash
docker run --rm -it \
  -e DISPLAY="$DISPLAY" \
  -e QT_X11_NO_MITSHM=1 \
  -v /tmp/.X11-unix:/tmp/.X11-unix:rw \
  mv3d
```

После завершения работы уберите временное разрешение:

```bash
xhost -si:localuser:root
```

Если Docker image ещё не собран, выполните из корня репозитория:

```bash
docker build -t mv3d .
```

> GUI-запуск предназначен для Linux с X11/XWayland. Для Windows, macOS и систем без графической сессии потребуется запуск .exe файла. Смотри Releases.

## Установка для разработки

Требуются Python 3.12+ и [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run python -m mv3d check
uv run pytest
```

## Основные команды

Все команды запускаются из корня репозитория.

| Команда | Назначение |
|---|---|
| `uv run python -m mv3d ui` | Запустить интерфейс PyQt6 |
| `uv run python -m mv3d track` | Выполнить трекинг и сохранить результаты |
| `uv run python -m mv3d csv` | Сохранить таблицы и графики |
| `uv run python -m mv3d video` | Создать видео с детекциями |
| `uv run python -m mv3d score <папка_прогона>` | Посчитать ошибки по готовому треку |
| `uv run python -m mv3d detect <видео>` | Обработать один ролик |
| `uv run python -m mv3d check` | Проверить основные зависимости |
| `uv run python -m mv3d train` | Запустить обучение модели |

# Пример запуска на 300 кадрах:

```bash
uv run python -m mv3d track \
  --config configs/cameras.yml \
  --frames 300 \
  --out outputs
```

`--frames 0` обрабатывает все кадры. Порог уверенности детектора задаётся через `--score` (по умолчанию 0.15).

## Входные данные

Конфигурация камер находится в `configs/cameras.yml`.

Для каждой камеры задаются:
- путь к видео;
- путь к CSV-калибровке;
- фокусное расстояние.

Видео и калибровка должны соответствовать одной камере и иметь согласованный порядок кадров.

Пример:

```yaml
image_width: 1280
image_height: 720
sensor_width_mm: 23.76
sensor_height_mm: 13.365
object_plane_z_cm: 300.0
cameras:
  cam1:
    video: configs/cam1.mp4
    calibration: configs/calibration/object_transform_CineCameraActor1.csv
    focal_mm: 35.0
```

Эталонная траектория для оценки:

`configs/calibration/object_transform_SM_AA_track.csv`

## Результаты

Прогоны сохраняются в `outputs/track_<время>/`.

| Файл | Содержимое |
|---|---|
| `track.csv` | 3D-координаты по кадрам, в сантиметрах |
| `camN.csv` | Монокулярные оценки отдельных камер |
| `errors.csv` | Ошибки относительно эталона |
| `coordinates_time.png` | Координаты X, Y, Z во времени |
| `trajectory_topdown.png` | Траектория сверху |
| `camN.mp4` | Видео с визуализацией |
| `space.png` | Изображение 3D-сцены |

## Модель

Используется [RF-DETR Nano](https://github.com/roboflow/rf-detr) для обнаружения класса `truck`.

Если существует `weights/rfdetr-nano-truck.pth`, приложение использует эти веса. Иначе загружается предобученная модель COCO; при первом запуске может потребоваться интернет для скачивания весов.

# Обучить модель:

```bash
uv run python -m mv3d train \
  --stride 12 --score 0.25 --epochs 8 --batch-size 4 \
  --dataset data/truck --output outputs/rfdetr_nano \
  --weights weights/rfdetr-nano-truck.pth
```

## Тесты и проверки

Запустить тесты:

```bash
uv run pytest
```

Проверить стиль и форматирование:

```bash
uv run ruff check .
uv run ruff format --check .
```

## Структура проекта

```text
src/mv3d/
  cli.py
  calibration/
  detection/
  geometry/
  tracking/
  ui/
configs/
tests/
```
