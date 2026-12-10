# OCR Brick

This Brick provides a Python® interface for Optical Character Recognition (OCR) on images using the EasyOCR model accelerated on the board's Neural Processing Unit (NPU). Given an image, it returns the recognized text in reading order along with the position and confidence of every detected text region.

## Overview

The OCR Brick allows you to:

- Extract visible text from image files, encoded image bytes, or camera frames locally on the board.
- Get the recognized text in reading order, as a single line or separated by newlines, with per-region positions and confidence scores.
- Constrain recognition to specific characters (such as digits on a meter) and read sideways or upside-down text.

## Features

- Runs the pre-loaded EasyOCR model offline on the Qualcomm® Hexagon™ NPU, with no internet connection or API keys required
- Accepts file paths (`str` or `Path`), encoded image bytes (JPEG or PNG), or NumPy arrays (grayscale, BGR, or BGRA, such as frames from `Camera.capture()`)
- Returns an `OcrResult` in reading order:
  - `result.text` (and `str(result)`): the overall combined text
  - `result.detections`: list of `TextDetection` objects, one per detected text region, each with its own text, confidence, and position
- Reports both axis-aligned bounding boxes (`bounding_box_xyxy`) and four-vertex polygons (`polygon`) in the input image's pixel coordinates
- Supports confidence filtering, decoder-level character allowlists, multi-orientation reading, and single-line or multi-line output
- Downscales large images automatically and applies EXIF orientation when decoding encoded photos
- Thread-safe blocking API with no `App.run()` loop required

## Prerequisites

- **Supported board**: Arduino® VENTUNO™ Q (`ventunoq`).
- **Image source**: A local image file inside your app, encoded image bytes, or a connected USB/CSI camera for live frames.

**Tip:** Use a USB-C® Hub with USB-A connectors to connect commercial USB webcams.

## Code example and usage

### Read text from an image file

`extract_text()` is a single blocking call:

```python
from arduino.app_bricks.ocr import OCR

ocr = OCR()
result = ocr.extract_text("assets/photo.jpg")
print(result.text)
```

### Read text from a camera frame

Pass a BGR frame from the `Camera` peripheral directly to `extract_text()` and inspect `result.detections` for per-region text, confidence, and coordinates:

```python
from arduino.app_bricks.ocr import OCR
from arduino.app_peripherals.camera import Camera

ocr = OCR()

with Camera() as camera:
    frame = camera.capture()
    if frame is not None:
        result = ocr.extract_text(frame)
        for detection in result.detections:
            print(f"{detection.text} ({detection.confidence:.2f}) at {detection.bounding_box_xyxy}")
```

**Note:** `OCR` runs on demand without a background loop, so you can call `extract_text()` in a standalone script or from callbacks and UI handlers inside `App.run()`.

### Filter characters, rotate, and keep lines separate

Set `confidence` and `allowlist` on the constructor when reading constrained text such as meters or serial numbers, and override `rotation` or `single_line` per call when needed:

```python
from arduino.app_bricks.ocr import OCR

# Read only digits and decimal points with a higher confidence threshold
meter_ocr = OCR(confidence=0.5, allowlist="0123456789.")
reading = meter_ocr.extract_text("assets/meter.jpg")
print(reading.text)

# Override rotation or line formatting per call
ocr = OCR()
sideways = ocr.extract_text("assets/page.jpg", rotation=90)      # text running top to bottom
label = ocr.extract_text("assets/label.jpg", single_line=False)  # one piece of text per line
```

## Understanding the Result

`extract_text()` returns an `OcrResult`. Converting it to a string (`str(result)` or `print(result)`) yields the same string as `result.text`.

| Attribute    | Type                  | Description |
| ------------ | --------------------- | ----------- |
| `text`       | `str`                 | Recognized strings joined in reading order by single spaces (`single_line=True`) or newlines (`single_line=False`). Empty (`""`) if none found. |
| `detections` | `list[TextDetection]` | One `TextDetection` per detected text region, in reading order. |

Each entry in `result.detections` is a `TextDetection`:

| Attribute           | Type                        | Description |
| ------------------- | --------------------------- | ----------- |
| `text`              | `str`                       | Recognized text for this region. |
| `confidence`        | `float`                     | Recognition confidence in `[0.0, 1.0]`. |
| `bounding_box_xyxy` | `tuple[int, int, int, int]` | Axis-aligned rectangle `(x1, y1, x2, y2)` enclosing the text, in input image pixels. |
| `polygon`           | `list[tuple[int, int]]`     | Four `(x, y)` vertices in input image pixels, ordered top-left, top-right, bottom-right, bottom-left as read. |

For horizontal text, `polygon` and `bounding_box_xyxy` coincide. For slanted text, `polygon` gives the rotated region while `bounding_box_xyxy` gives the straight rectangle enclosing it. When text is read through `rotation`, the first vertex of `polygon` marks where the text starts rather than the image's top-left corner.

## Configuration

`OCR(confidence=0.3, allowlist=None, rotation=None, single_line=True, timeout=30.0)`

| Parameter     | Type                               | Default | Description |
| ------------- | ---------------------------------- | ------- | ----------- |
| `confidence`  | `float`                            | `0.3`   | Minimum confidence in `[0.0, 1.0]`. Detections below this threshold are dropped; pass `0.0` to return everything found. |
| `allowlist`   | `str` \| `None`                    | `None`  | Restricts decoding to these characters (e.g., `"0123456789"`). Applied during decoding so excluded characters are not emitted. |
| `rotation`    | `Iterable[int]` \| `int` \| `None` | `None`  | Extra counter-clockwise angles in degrees (`90`, `180`, `270`) to try alongside upright (`0`). Overridable per call. |
| `single_line` | `bool`                             | `True`  | Joins detections with single spaces (`True`) or newlines (`False`). Overridable per call. |
| `timeout`     | `float`                            | `30.0`  | Maximum seconds `extract_text()` waits for the model runner, including connection retries while the container starts up. |

Use `rotation=90` for text running top to bottom, `270` for bottom to top, `180` for upside-down text, or `[90, 270]` when the direction is unknown. The image is always read upright as well, and a rotated reading wins only when it is clearly more confident. Each extra angle runs one more full detection and recognition pass, so leave `rotation` unset for upright images. Pass `rotation=[]` to `extract_text()` to force an upright-only read for a single call.

**Note:** Smartphone photos usually do not need `rotation`, because EXIF orientation is applied when encoded images are decoded.

## Methods

- **`extract_text(image, rotation=None, single_line=None) -> OcrResult`**: Sends `image` (`np.ndarray | bytes | str | Path`) to the OCR model runner, blocks until inference finishes, and returns an `OcrResult`. Concurrent calls on the same `OCR` instance are serialized. Passing `rotation` or `single_line` overrides the constructor setting for that call only (`rotation=[]` forces upright only).

## Errors

- **`OcrError`** (subclass of `AppError`): Raised by `extract_text()` if the OCR model runner cannot be reached or does not answer within `timeout`.
- **`ValueError`**: Raised if `confidence` is outside `[0.0, 1.0]` (or not a number), `rotation` contains an angle other than `0`, `90`, `180`, or `270`, or `image` cannot be decoded.
- **`TypeError`**: Raised by `extract_text()` if `image` is not a NumPy array, bytes-like object, or file path.
- **`FileNotFoundError`**: Raised by `extract_text()` if `image` is a file path that does not exist.
- **`RuntimeError`**: Raised by the constructor if the companion service configuration or host address cannot be resolved.

## Working Principle

The Brick runs a companion `ocr-runner` container alongside your app and sends images over local WebSockets. Both stages of the EasyOCR pipeline (text detection and text recognition) run as ONNX models on the Hexagon NPU using pre-compiled context binaries.

The bundled recognizer (`english_g2`) supports English letters (`A`–`Z`, `a`–`z`), digits (`0`–`9`), standard ASCII punctuation and symbols, and the Euro sign (`€`). Non-Latin scripts and accented characters are not supported by the built-in model. Line-final punctuation such as `!`, `.`, `/`, or `_` can occasionally be misread or dropped; set `allowlist` when reading constrained text such as digits or codes.

The detector evaluates the whole image scaled to 800 x 608 px, so text needs to be roughly at least 1.5% of the image height to be found (a full A4 page photographed from afar is too small: crop the region or move closer). Sending more pixels does not improve detection beyond that point, so the Brick automatically downscales images larger than 2048 px on their longest side and lowers JPEG quality if needed to stay under the runner's 1 MB WebSocket limit. Positions in the result always refer to the original image. Dense images with many text regions take longer because each region requires one recognizer pass, and `rotation` repeats detection and recognition once per extra angle.
