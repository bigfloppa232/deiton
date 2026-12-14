import json
import os
import re
import threading
import time
from pathlib import Path

import cv2
import numpy as np


# ============================================================
# Пути
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "dataset"
WEIGHTS_DIR = BASE_DIR / "weights"

os.chdir(BASE_DIR)


# ============================================================
# 0. Проверка четырёх настоящих моделей
# ============================================================

REQUIRED_WEIGHTS = (
    "windows_4.pt",
    "shells.pt",
    "bottom_glass_new_v3.pt",
    "welding_new_2.pt",
)


def validate_weights():
    missing = []
    empty = []

    for name in REQUIRED_WEIGHTS:
        path = WEIGHTS_DIR / name

        if not path.is_file():
            missing.append(str(path))
        elif path.stat().st_size == 0:
            empty.append(str(path))

    if missing or empty:
        message = ["Не найдены необходимые модели."]

        if missing:
            message.append("\nОтсутствуют:")
            message.extend(f"  - {path}" for path in missing)

        if empty:
            message.append("\nПустые файлы:")
            message.extend(f"  - {path}" for path in empty)

        message.append(
            "\n\nФайлы должны находиться непосредственно в папке:\n"
            f"  {WEIGHTS_DIR}\n"
            "Лишней вложенности weights/weights/ быть не должно."
        )

        raise FileNotFoundError("\n".join(message))

    print("[WEIGHTS] Настоящие модели:")

    for name in REQUIRED_WEIGHTS:
        path = WEIGHTS_DIR / name
        size_mb = path.stat().st_size / (1024 * 1024)
        print(f"  {name}: {size_mb:.2f} МБ")

    print("[WEIGHTS] side_glass.pt не требуется и отключена")


validate_weights()


# ============================================================
# 1. Загрузка dataset
# ============================================================

IMAGE_EXTS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp",
    ".tif",
    ".tiff",
}

ROLES = ("LEFT", "MIDDLE", "RIGHT")


def load_role_mapping():
    mapping_path = BASE_DIR / "camera_mapping.json"

    try:
        with open(mapping_path, encoding="utf-8") as file:
            mapping = json.load(file)
    except Exception as exc:
        print(
            f"[DATASET] camera_mapping.json не прочитан ({exc}). "
            f"Использую LEFT=2 MIDDLE=1 RIGHT=0"
        )
        mapping = {
            "LEFT": 2,
            "MIDDLE": 1,
            "RIGHT": 0,
        }

    role_by_index = {}

    for key, value in mapping.items():
        key_string = str(key).upper()
        value_string = str(value).upper()

        if key_string in ROLES:
            role_by_index[int(value)] = key_string

        elif value_string in ROLES:
            role_by_index[int(key)] = value_string

    if not role_by_index:
        role_by_index = {
            2: "LEFT",
            1: "MIDDLE",
            0: "RIGHT",
        }

    print(f"[DATASET] Маппинг камер: {role_by_index}")
    return role_by_index


ROLE_BY_INDEX = load_role_mapping()


def pick_role_file(files, role):
    exact = [
        file
        for file in files
        if file.stem.upper() == role
    ]

    if len(exact) == 1:
        return exact[0]

    loose = [
        file
        for file in files
        if role in file.stem.upper()
    ]

    if len(loose) == 1:
        return loose[0]

    return None


def load_parts(root):
    if not root.is_dir():
        raise FileNotFoundError(
            f"Не найдена папка датасета: {root}"
        )

    parts = []

    part_dirs = sorted(
        (
            path
            for path in root.iterdir()
            if path.is_dir()
        ),
        key=lambda path: path.name,
    )

    for part_dir in part_dirs:
        images = [
            file
            for file in part_dir.iterdir()
            if (
                file.is_file()
                and file.suffix.lower() in IMAGE_EXTS
            )
        ]

        entry = {
            "_name": part_dir.name,
        }

        for role in ROLES:
            entry[role] = pick_role_file(images, role)

        if all(entry[role] is not None for role in ROLES):
            parts.append(entry)
        else:
            missing = [
                role
                for role in ROLES
                if entry[role] is None
            ]

            print(
                f"[DATASET] Пропускаю {part_dir.name}: "
                f"нет {missing}"
            )

    if not parts:
        raise FileNotFoundError(
            f"В {root} нет деталей с LEFT/MIDDLE/RIGHT"
        )

    print(f"[DATASET] Загружено деталей: {len(parts)}")
    print(
        "[DATASET] Порядок: "
        + ", ".join(part["_name"] for part in parts)
    )

    return parts


class PhotoDeck:
    def __init__(self, parts):
        self.parts = parts
        self.index = 0
        self._cache = {}
        self._lock = threading.RLock()

    def frame_for(self, camera_index):
        role = ROLE_BY_INDEX.get(camera_index)

        if role is None:
            return np.full(
                (720, 1280, 3),
                128,
                dtype=np.uint8,
            )

        return self.capture_single(role)

    def capture_single(self, role):
        with self._lock:
            part = self.parts[self.index]
            path = part[role]
            cache_key = (self.index, role)

            if cache_key not in self._cache:
                data = np.fromfile(
                    str(path),
                    dtype=np.uint8,
                )

                frame = cv2.imdecode(
                    data,
                    cv2.IMREAD_COLOR,
                )

                if frame is None:
                    raise RuntimeError(
                        f"Не удалось прочитать фото: {path}"
                    )

                self._cache[cache_key] = frame

            return self._cache[cache_key].copy()

    def advance(self):
        with self._lock:
            previous_index = self.index
            self.index = (self.index + 1) % len(self.parts)

            self._cache.clear()

            if self.index == 0 and previous_index != 0:
                print(
                    f"[DATASET] Все {len(self.parts)} деталей "
                    f"показаны. Начинаю новый круг."
                )

            name = self.parts[self.index]["_name"]

            print(
                f"[DATASET] Шаг ленты -> {name} "
                f"({self.index + 1}/{len(self.parts)})"
            )
            return {"moved": True}


PHOTO_DECK = PhotoDeck(load_parts(DATASET_DIR))


# ============================================================
# 2. Виртуальные камеры
# ============================================================

class FakeVideoCapture:
    def __init__(self, index):
        self.index = int(index)
        self._opened = True

    def isOpened(self):
        return self._opened

    def read(self):
        return True, PHOTO_DECK.frame_for(self.index)

    def release(self):
        self._opened = False

    def set(self, *args, **kwargs):
        return True

    def get(self, *args, **kwargs):
        return 0.0


cv2.VideoCapture = FakeVideoCapture


# ============================================================
# 3. Виртуальный контроллер
# ============================================================

import serial
from serial.tools import list_ports


with open(
    BASE_DIR / "calibration.json",
    encoding="utf-8",
) as calibration_file:
    CALIBRATION = json.load(calibration_file)


LIMMAX_BY_AXIS = {
    0: int(
        CALIBRATION.get(
            "dist1_open_position",
            360,
        )
    ),
    1: int(
        CALIBRATION.get(
            "dist2_cleanup_position",
            360,
        )
    ),
}

AXIS_CONFIG = "\r\n".join(
    (
        f"AXIS{axis} speed=300 accel=100 "
        f"limMin=0 limMax={LIMMAX_BY_AXIS.get(axis, 360)}"
    )
    for axis in range(2)
) + "\r\n"


class FakePortInfo:
    def __init__(self):
        self.device = "COM_FAKE"
        self.name = "COM_FAKE"
        self.description = "USB-SERIAL CH340 (COM_FAKE)"
        self.hwid = "USB VID:PID=1A86:7523 SER=FAKE001"

        self.vid = 0x1A86
        self.pid = 0x7523

        self.serial_number = "FAKE001"
        self.location = "1-1"
        self.manufacturer = "wch.cn"
        self.product = "USB2.0-Serial"
        self.interface = None

        self.usb_device_path = "/dev/bus/usb/001/FAKE"
        self.device_path = "COM_FAKE"
        self.subsystem = "usb-serial"
        self.usb_interface_path = None

    def __iter__(self):
        return iter((
            self.device,
            self.description,
            self.hwid,
        ))

    def __getitem__(self, index):
        return (
            self.device,
            self.description,
            self.hwid,
        )[index]

    def __str__(self):
        return f"{self.device} - {self.description}"

    def usb_info(self):
        return (
            f"USB VID:PID={self.vid:04X}:{self.pid:04X} "
            f"SER={self.serial_number}"
        )

    def usb_description(self):
        return self.description

    def apply_usb_info(self):
        pass


FAKE_PORTS = [FakePortInfo()]


def fake_comports(*args, **kwargs):
    return FAKE_PORTS


def fake_grep(*args, **kwargs):
    return iter(FAKE_PORTS)


list_ports.comports = fake_comports
list_ports.grep = fake_grep


class FakeSerial:
    def __init__(self, *args, **kwargs):
        self.is_open = True
        self._buffer = b""

        self.port = kwargs.get(
            "port",
            args[0] if args else "COM_FAKE",
        )

        self.baudrate = kwargs.get(
            "baudrate",
            115200,
        )

        self.timeout = kwargs.get(
            "timeout",
            1,
        )

        self.write_timeout = kwargs.get(
            "write_timeout",
            1,
        )

        self._last_step = "0"
        self._homed = False

        self._axis_state = {
            axis: {
                "pos": 0,
                "tgt": 0,
                "mov": 0,
                "en": 1,
                "home": 0,
                "homed": 1,
                "lim": 1,
                "es": 0,
            }
            for axis in range(2)
        }

    def _make_axis_status(self):
        lines = []

        for axis_index, state in self._axis_state.items():
            lines.append(
                f"AXIS{axis_index} "
                f"POS={state['pos']} "
                f"TGT={state['tgt']} "
                f"MOV={state['mov']} "
                f"EN={state['en']} "
                f"HOME={state['home']} "
                f"HOMED={state['homed']} "
                f"LIM={state['lim']} "
                f"ES={state['es']}"
            )

        return "\r\n".join(lines) + "\r\n"

    def _conveyor_status(self):
        return (
            f"MOV=0 WAIT=0 "
            f"STEP={self._last_step} "
            f"lastErr=0\r\n"
        ).encode("ascii")

    def write(self, data):
        try:
            command = data.decode(
                "ascii",
                errors="ignore",
            ).strip()
        except Exception:
            command = ""

        if command == "I11":
            self._buffer += AXIS_CONFIG.encode("ascii")

        elif command == "I10":
            self._buffer += (
                self._make_axis_status().encode("ascii")
            )

        elif command == "I1":
            self._buffer += b"0\r\n"

        elif command == "I2":
            self._buffer += self._conveyor_status()

        elif command.startswith("G3"):
            match = re.search(r"N(\d+)", command)
            sequence = match.group(1) if match else "0"

            self._last_step = sequence

            if self._homed:
                PHOTO_DECK.advance()
            else:
                print(
                    f"[DATASET] boot-шаг G3 N{sequence}, "
                    f"деталь не меняется"
                )

            self._buffer += (
                f"ACK G3 STEP={sequence}\r\n"
            ).encode("ascii")

        elif command.startswith("G27"):
            # Реальный формат проекта:
            #   G27 S360 P0
            #   G27 S0 P1
            #
            # S — целевая позиция.
            # P — номер оси:
            #   0 = DIST1
            #   1 = DIST2

            print(
                f"[FAKE COM] Получена команда: {command}"
            )

            target_match = re.search(
                r"(?:^|\s)S(-?\d+)(?=\s|$)",
                command,
            )

            axis_match = re.search(
                r"(?:^|\s)P(\d+)(?=\s|$)",
                command,
            )

            if target_match and axis_match:
                target = int(target_match.group(1))
                axis_index = int(axis_match.group(1))

                state = self._axis_state.get(axis_index)

                if state is None:
                    print(
                        "[FAKE COM WARNING] "
                        f"Неизвестная ось: {axis_index}"
                    )
                else:
                    # Виртуальная ось мгновенно достигает цели.
                    state["tgt"] = target
                    state["pos"] = target
                    state["mov"] = 0

                    print(
                        f"[FAKE AXIS] AXIS{axis_index} "
                        f"-> POS={target}, TGT={target}"
                    )
            else:
                print(
                    "[FAKE COM WARNING] "
                    f"Не удалось разобрать G27: {command!r}. "
                    f"Ожидался формат: "
                    f"G27 S<position> P<axis>"
                )

            self._buffer += (
                self._make_axis_status().encode("ascii")
            )

        elif command.startswith("G28"):
            if not self._homed:
                print(
                    "[DATASET] Homing завершён. "
                    "Переключение деталей разрешено."
                )

            self._homed = True

            for state in self._axis_state.values():
                state["tgt"] = 0
                state["pos"] = 0
                state["mov"] = 0

            self._buffer += (
                self._make_axis_status().encode("ascii")
            )

        else:
            self._buffer += self._conveyor_status()

        return len(data)

    def flush(self):
        pass

    def reset_input_buffer(self):
        self._buffer = b""

    def reset_output_buffer(self):
        pass

    def read(self, size=1):
        data = self._buffer[:size]
        self._buffer = self._buffer[size:]
        return data

    def read_all(self):
        data = self._buffer
        self._buffer = b""
        return data

    def readline(self):
        if b"\n" in self._buffer:
            line, self._buffer = self._buffer.split(
                b"\n",
                1,
            )
            return line + b"\n"

        line = self._buffer
        self._buffer = b""
        return line

    def read_until(
        self,
        expected=b"\n",
        size=None,
    ):
        if expected in self._buffer:
            index = (
                self._buffer.index(expected)
                + len(expected)
            )

            data = self._buffer[:index]
            self._buffer = self._buffer[index:]
            return data

        data = self._buffer
        self._buffer = b""
        return data

    def cancel_read(self):
        pass

    def cancel_write(self):
        pass

    @property
    def in_waiting(self):
        return len(self._buffer)

    @property
    def out_waiting(self):
        return 0

    def close(self):
        self.is_open = False

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


serial.Serial = FakeSerial


if not hasattr(serial, "SerialException"):
    class FakeSerialException(Exception):
        pass

    serial.SerialException = FakeSerialException


# ============================================================
# 4. Отключение side_glass.pt
# ============================================================

# Разрешаем отсутствие только отключённой модели.
# Для остальных файлов проверки остаются настоящими.

_original_os_exists = os.path.exists
_original_os_isfile = os.path.isfile
_original_path_exists = Path.exists
_original_path_is_file = Path.is_file


def is_side_glass_path(path):
    try:
        return (
            Path(os.fspath(path)).name.lower()
            == "side_glass.pt"
        )
    except Exception:
        return False


def os_exists_without_side_glass(path):
    if is_side_glass_path(path):
        return True

    return _original_os_exists(path)


def os_isfile_without_side_glass(path):
    if is_side_glass_path(path):
        return True

    return _original_os_isfile(path)


def path_exists_without_side_glass(self):
    if self.name.lower() == "side_glass.pt":
        return True

    return _original_path_exists(self)


def path_is_file_without_side_glass(self):
    if self.name.lower() == "side_glass.pt":
        return True

    return _original_path_is_file(self)


os.path.exists = os_exists_without_side_glass
os.path.isfile = os_isfile_without_side_glass
Path.exists = path_exists_without_side_glass
Path.is_file = path_is_file_without_side_glass


import torch
import ultralytics


REAL_YOLO = ultralytics.YOLO


class EmptySideGlassBoxes:
    """
    Пустой результат только для отключённой side_glass.

    Поля являются настоящими torch.Tensor, поэтому штатный код
    boxes.xyxy.cpu().numpy() работает без ошибок.
    """

    def __init__(self):
        self.xyxy = torch.empty(
            (0, 4),
            dtype=torch.float32,
        )

        self.conf = torch.empty(
            (0,),
            dtype=torch.float32,
        )

        self.cls = torch.empty(
            (0,),
            dtype=torch.float32,
        )

        self.data = torch.empty(
            (0, 6),
            dtype=torch.float32,
        )

        self.id = None
        self.is_track = False
        self.orig_shape = (720, 1280)

    def __len__(self):
        return 0

    def __iter__(self):
        return iter(())

    def cpu(self):
        return self


class EmptySideGlassResult:
    def __init__(self, source=None):
        self.boxes = EmptySideGlassBoxes()
        self.masks = None
        self.names = {}

        if isinstance(source, np.ndarray):
            self.orig_img = source.copy()
            self.orig_shape = source.shape[:2]
        else:
            self.orig_img = np.zeros(
                (720, 1280, 3),
                dtype=np.uint8,
            )
            self.orig_shape = (720, 1280)

        self.boxes.orig_shape = self.orig_shape
        self.path = ""
        self.speed = {}

    def plot(self, *args, **kwargs):
        return self.orig_img.copy()

    def cpu(self):
        return self


class DisabledSideGlassYOLO:
    """
    Ничего не загружает и всегда возвращает ноль детекций.
    """

    def __init__(self):
        self.names = {}

    def _infer(self, source=None):
        if isinstance(source, (list, tuple)):
            return [
                EmptySideGlassResult(frame)
                for frame in source
            ]

        return [
            EmptySideGlassResult(source)
        ]

    def predict(
        self,
        source=None,
        *args,
        **kwargs,
    ):
        return self._infer(source)

    def __call__(
        self,
        source=None,
        *args,
        **kwargs,
    ):
        return self._infer(source)

    def to(self, *args, **kwargs):
        return self


def yolo_without_side_glass(
    model=None,
    *args,
    **kwargs,
):
    """
    Четыре нужные модели передаются настоящему YOLO.
    Вместо side_glass возвращается отключённая модель.
    """

    if (
        model is not None
        and is_side_glass_path(model)
    ):
        print(
            "[VISION] side_glass.pt пропущена: "
            "модель отключена в main2.py"
        )

        return DisabledSideGlassYOLO()

    if model is None:
        return REAL_YOLO(
            *args,
            **kwargs,
        )

    return REAL_YOLO(
        model,
        *args,
        **kwargs,
    )


ultralytics.YOLO = yolo_without_side_glass


# ============================================================
# 4.1. Удержание кадров с обводкой после анализа
# ============================================================

# Сколько секунд показывать результат с рамками и подписями H:...
# Можно изменить, например, на 2.0, 6.0 или 8.0.
DEBUG_REVIEW_HOLD_SECONDS = 4.0


def install_debug_review_hold():
    """
    Удерживает опубликованные debug-кадры перед следующим MOTION.

    Пауза выполняется только в потоке производственного цикла.
    Интерфейс продолжает работать, а следующая фотография и шаг G3
    начинаются только после завершения показа результата.
    """
    from core.cycle.orchestrator import ProductionCycle

    original_run_once = ProductionCycle._run_once

    def run_once_with_review_hold(self, *args, **kwargs):
        # Штатно выполняем захват, анализ, правила и PUBLISH.
        result = original_run_once(
            self,
            *args,
            **kwargs,
        )

        # После PUBLISH live-preview ещё не возобновился.
        # Удерживаем кадры с обводкой до следующего MOTION.
        if DEBUG_REVIEW_HOLD_SECONDS > 0:
            print(
                f"[REVIEW] Показ результата с обводкой: "
                f"{DEBUG_REVIEW_HOLD_SECONDS:.1f} с"
            )

            time.sleep(DEBUG_REVIEW_HOLD_SECONDS)

        return result

    ProductionCycle._run_once = run_once_with_review_hold

    print(
        f"[REVIEW] Удержание debug-кадров включено: "
        f"{DEBUG_REVIEW_HOLD_SECONDS:.1f} с после каждого анализа"
    )


install_debug_review_hold()


# ============================================================
# 5. Запуск приложения
# ============================================================

def create_training_app():
    from training.collector import TrainingConfig
    from training.server import create_app

    # У разметки своя позиция в наборе фотографий и свой кэш кадров.
    training_deck = PhotoDeck(PHOTO_DECK.parts)
    return create_app(
        config=TrainingConfig(
            root_folder=os.environ.get("TRAINING_ROOT", "training_datasets"),
            camera_roles=ROLES,
        ),
        frame_source=training_deck,
        conveyor=training_deck,
    )


if __name__ == "__main__":
    print("[MAIN2] Запуск симуляции с dataset")
    print("[MAIN2] Камеры и COM-контроллер виртуальные")
    print("[MAIN2] Настоящих моделей инспекции: 4")
    print("[MAIN2] side_glass исключена из inference")

    print(
        f"[MAIN2] Показ обводки после анализа: "
        f"{DEBUG_REVIEW_HOLD_SECONDS:.1f} с"
    )

    print(
        "[MAIN2] VISION_DEVICE="
        + os.environ.get(
            "VISION_DEVICE",
            "auto",
        )
    )

    from application.bootstrap import run_application

    run_application(training_app=create_training_app())
