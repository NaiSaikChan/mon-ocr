# Mon OCR

OCR for printed **Mon** (`mnw`), made by fine-tuning [Surya OCR 2.5](https://huggingface.co/datalab-to/surya-ocr-2.5) with LoRA.

This repository has everything needed to make training images from Mon text, train on an Apple Silicon Mac or an NVIDIA GPU, measure the errors, and read images.

It reads a cropped image of **one line or one paragraph**. Full pages, tables and handwriting are not trained or tested.

## Results

Character accuracy (100% − character error rate) of the current model:

| Test images | Accuracy |
|---|---|
| 24 crops from real printed material (1,287 characters) | **97.5%** |
| 300 computer-made lines (model after the line stage) | 99.0% |
| 100 computer-made paragraphs | 97.1% |

None of the 24 real crops were used in training. That set is small, so expect other material to differ. Curly and straight quotes count as equal in the real-crop result.

Known weak points: bold or decorative headings, faded print, look-alike letters (such as `ဝ်` and `ၚ်`), and, rarely, text that repeats in a loop.

## Requirements

**To read images:** Python 3.10 or newer and about 1.4 GB for the model. A GPU is optional, but the CPU is slower.

**To train on a Mac:**

- Apple Silicon (M1 or newer) with macOS 14 or newer
- 16 GB of memory or more
- 15 GB of free disk space
- [Homebrew](https://brew.sh)

**To train on Linux:** an NVIDIA GPU. The published model was trained on a 40 GB A100.

`transformers` must be **5.17.0**. Version 5.18 and later load Surya's tokenizer incorrectly and produce broken characters.

## Read images with the trained model

The model is on Hugging Face: [`saikchan/surya-mon-ocr`](https://huggingface.co/saikchan/surya-mon-ocr). The script downloads it (1.4 GB) the first time.

```bash
pip install "transformers==5.17.0" torch torchvision pillow
python mon_ocr.py line1.png line2.png
```

Add `--json` to print one JSON object per image. The script uses an NVIDIA GPU, an Apple GPU or the CPU, whichever it finds; choose one with `--device cuda`, `mps` or `cpu`.

From Python:

```python
from mon_ocr import MonOCR

ocr = MonOCR()
print(ocr.read("line1.png"))
```

For good results, crop to one line or one paragraph, keep the text level, and leave a small margin.

## Train your own model

### 1. Install

On a Mac:

```bash
git clone https://github.com/NaiSaikChan/mon-ocr.git
cd mon-ocr
bash setup.sh
```

This installs the libraries into `.venv`, downloads the base model (1.4 GB) and checks the Mac. It ends with `✅ Ready`.

<details>
<summary>On Linux with an NVIDIA GPU</summary>

Training was run on Google Colab with these library versions. Other Linux systems are not tested.

```bash
sudo apt-get install -y libfribidi0
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.lock flash-linear-attention
cp configs/published.toml config.toml
./mon doctor
```

`configs/published.toml` is set for a 40 GB GPU. Lower `batch` if memory runs out; 8 worked for lines on a 24 GB L4.

</details>

### 2. Add your data

| Folder | What goes in | Included |
|---|---|---|
| `input/text/` | Mon text as `.txt` (Unicode, UTF-8), one paragraph per line | `MonText4OCR.txt` |
| `input/fonts/` | `.ttf` or `.otf` fonts that support Mon | Four fonts |
| `input/real/` | Test images with their true text: `0001.png` and `0001.txt` | No |

The included text is small (about 23,000 characters). To add the Mon Wikipedia:

```bash
uv pip install --python .venv/bin/python pyarrow
.venv/bin/python scripts/get_wikipedia.py
```

On Linux without `uv`, install it with `.venv/bin/pip install pyarrow`.

Wikipedia text is under [CC BY-SA](https://creativecommons.org/licenses/by-sa/4.0/).

### 3. Train

Do every step for `line`. When the results are good, repeat steps 2 to 6 with `paragraph`, which continues from the best line model.

| | Command | What it does | What to check |
|---|---|---|---|
| 1 | `./mon text` | Cleans and splits the text, checks the fonts | Every font you want to use has ✅ |
| 2 | `./mon render line` | Draws the text as images | In `work/images/line/preview.png`, the text in each image matches the green text |
| 3 | `./mon bench line` | Finds the fastest settings and estimates the time | The number of hours |
| 4 | `./mon eval line --with base` | Measures the original model | Keep the number to compare |
| 5 | `./mon train line` | Trains | Validation CER goes down |
| 6 | `./mon eval line` | Measures your model | Compare with step 4 |
| 7 | `./mon eval real` | Tests on your images in `input/real/` | The number that matters most |

`./mon status` shows what is done and which command comes next.

**CER** (character error rate) is the number of wrong, missing and extra characters per 100 true characters. Lower is better. Each `eval` writes an HTML page to `work/reports/` that shows the errors next to the images.

**Stopping and continuing.** Press Ctrl-C once to save and stop. Run the same `train` command to continue. `./mon train line --restart` starts over and keeps the old run under another name.

### 4. Use your model

```bash
./mon ocr image.png       # read an image
./mon merge paragraph     # write a full model to runs/paragraph/merged
```

The merged model also works with the standalone script: `python mon_ocr.py --model runs/paragraph/merged image.png`

## Settings

All settings are in [`config.toml`](config.toml). The settings of the published model are in [`configs/published.toml`](configs/published.toml).

You cannot reproduce the published model exactly from this repository. It was also trained with eight fonts that are not included, because their license does not clearly allow sharing, and its Wikipedia text was prepared slightly differently.

## Spelling in the output

- `င` is written as `ၚ`, because most fonts draw both the same.
- Look-alikes `ဝ` (letter) and `၀` (digit) are chosen from their neighbours.
- Line breaks are not kept: a paragraph comes back as one line of text.

## Problems

| Message | What to do |
|---|---|
| `Out of GPU memory` | Close other apps and run again. If it happens again, lower `batch` in `config.toml` and use `--restart` |
| `loss is no longer a number` | Set `dtype = "float32"` in `config.toml` |
| `FriBiDi not found` | Run `brew install fribidi`, and always start with `./mon` |
| Training would take too long | Lower `train` in `[line.render]`, then run `render` and `bench` again |

## Project layout

```
mon_ocr.py       standalone reader for the trained model
mon, setup.sh    command entry point and Mac installer
config.toml      settings
monocr/          text rules, image rendering, training, evaluation
scripts/         download of training text
tests/           unit tests: .venv/bin/python -m unittest
input/           your text, fonts and real images
work/, runs/     created files: images and reports, trained models
```

## Contributing

Testing, corrections and code are welcome. See [CONTRIBUTING.md](CONTRIBUTING.md).

## License

- **Code:** [Apache License 2.0](LICENSE). See [NOTICE](NOTICE) for adapted code.
- **Text:** `input/text/MonText4OCR.txt` is shared with permission. It is not covered by the Apache License.
- **Fonts:** SIL Open Font License 1.1. See [input/fonts](input/fonts/README.md).
- **Models:** Surya OCR 2.5 and every model fine-tuned from it are under Datalab's [modified OpenRAIL-M license](https://huggingface.co/datalab-to/surya-ocr-2.5/blob/main/LICENSE), not the Apache License. They are free for research, personal use, and organizations under $5 million in revenue and funding, and may not be used to compete with Datalab. Read the license for the exact terms.

This project is not affiliated with or endorsed by Datalab.
