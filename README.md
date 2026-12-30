# Mon OCR

OCR for printed **Mon** (`mnw`), made by fine-tuning [Surya OCR 2.5](https://huggingface.co/datalab-to/surya-ocr-2.5) with LoRA.

This repository has everything needed to make training images from Mon text, train on an Apple Silicon Mac or an NVIDIA GPU, measure the errors, and read images.

It reads **whole pages**, including pages with two or three columns, and cropped images of one line or one paragraph. Handwriting is not trained or tested.

## Results

The trained model is called **Surya LoikMon OCR**. The one on Hugging Face is version 5, from December 2026. Character accuracy (100% − character error rate) without counting spaces:

| Test images | Version 3 | Version 4 | Version 5 |
|---|---|---|---|
| 4 whole real pages (4,936 characters) | 99.0% | 99.0% | **99.0%** |
| 24 crops from real printed material (1,233 characters) | 98.5% | 98.6% | **98.9%** |
| 10 newer crops with bold, decorative or worn print (266 characters) | 96.2% | **98.5%** | 98.1% |
| 16 corrected book pages (about 21,500 characters) | **98.4%** | 97.5% | 98.0% |
| 76 pages of four books whose other pages were used in training (137,504 characters) | – | 98.69% | **99.95%** |
| Table cells on those 76 pages that are completely right, in the right row and column (704 cells) | – | 0 | **699** |

**How to read these numbers.** None of these images were used in training. The last two rows are what to expect from more pages of a book the model knows, not from a new book: the same four books, with their fonts and layouts, were in the training. For other material the first four rows are the better guide. The sets are small, and they also helped to choose between trained versions, so they can be slightly too good. Curly and straight quotes, and long and short dashes, count as equal.

The corrected book pages were corrected in `./mon feedback`, starting from what version 3 had read, so its mistakes that nobody noticed count as correct. For six of these pages, from a dictionary, we have the exact text: there version 5 has 0.16% errors, version 4 has 1.14%, and the corrected text itself 1.17%.

**What is new in version 5.** It reads ruled tables as tables, and it was trained on the exact text of four books in Mon, Burmese and English: a Mon language textbook, a dictionary, an art book and a research work. The books are not ours to share, so neither their pages nor their text are in this repository. The finished model is a blend of 85% version 5 and 15% version 4, because that repeated itself less often on old scans with the same accuracy.

Known weak points:

- Old scans where the other side of the paper shines through. On 28 such magazine and book pages, one repeated itself in a loop (version 4: two). `./mon` then reads the page again in halves, but the worst pages stay unusable.
- Look-alike letters, such as `ဝ်` and `ၚ်` or `ွ` and `္ပ`, and Burmese `င` where Mon `ၚ` is meant or the other way round.
- Tables without lines come back as text, and joined cells become empty ones.
- Rows of dots before a page number, dots inside numbers such as 1.5.7, and faded print.

## Requirements

**To read images:** Python 3.10 or newer and about 1.4 GB for the model. A GPU is optional, but the CPU is slower.

**To train on a Mac:**

- Apple Silicon (M1 or newer) with macOS 14 or newer
- 16 GB of memory or more
- 15 GB of free disk space
- [Homebrew](https://brew.sh)

**To train on Linux:** an NVIDIA GPU. The published model was trained on a 40 GB A100. The two whole-page stages need about that much memory, so they do not fit on most Macs. Lines and paragraphs do.

`transformers` must be **5.17.0**. Version 5.18 and later load Surya's tokenizer incorrectly and produce broken characters.

## Read images with the trained model

The model, Surya LoikMon OCR, is on Hugging Face: [`saikchan/surya-mon-ocr`](https://huggingface.co/saikchan/surya-mon-ocr). The script downloads it (1.4 GB) the first time.

```bash
pip install "transformers==5.17.0" torch torchvision pillow
python mon_ocr.py --page page1.png page2.jpg   # whole pages
python mon_ocr.py line1.png line2.png          # crops of one line or one paragraph
```

Add `--json` to print one JSON object per image. The script uses an NVIDIA GPU, an Apple GPU or the CPU, whichever it finds; choose one with `--device cuda`, `mps` or `cpu`.

From Python:

```python
from mon_ocr import MonOCR

ocr = MonOCR()
print(ocr.read_page("page1.png"))   # a whole page
print(ocr.read("line1.png"))        # one line or one paragraph
```

A ruled table comes back as one line for each row: `| cell | cell |`.

For good results, use one page per image, keep the text level, and leave a small margin.

## Use it in the browser

`./mon app` does the whole job in one window: add a PDF or pictures, choose the pages, read them, correct the text next to the original, and save it as Word, PDF, EPUB or plain text. It is made for people who do not use the command line. The screen is in Burmese, Mon and English.

```bash
git clone https://github.com/NaiSaikChan/mon-ocr.git
cd mon-ocr
bash setup.sh      # once, on a Mac with Apple Silicon
./mon app          # opens the browser; press Ctrl-C in the Terminal to stop
```

1. **Add files.** Choose or drop PDF, PNG and JPEG files. Several files become one document.
2. **Choose pages.** All pages of a PDF, or some of them: click the small pictures or write `1-10, 15`. Turn pages that lie sideways. You can add more pages later without losing the ones that are done.
3. **Check and correct.** The first pages are ready while the rest is still being read. A paragraph and its place in the picture are marked in the same color. Everything is saved while you type, and can be undone. *Find and replace* corrects a mistake on all pages at once. Pages where text may be missing or repeated are marked.
   If the blocks in the picture are wrong, use *Draw block*: the part you drag around is read at once, and only that part. It replaces older blocks under it. *Clear all blocks* empties one page, and *Show blocks* hides or shows the frames.
   For **bold** and *italic*, select the text and click *B* or *I* (⌘B, ⌘I). Word, PDF and EPUB files keep them, plain text does not. The OCR itself does not find out what is bold in the picture.
4. **Export.** Choose the file type, the name and the pages. Word, PDF and EPUB files contain the font Pyidaungsu, so they look right on computers without a Mon font. Text can be searched in and copied from the PDF.
   These files also get a **cover** and the details of the book. The cover is the first page of the book, unless you choose your own PNG or JPEG picture or no cover. The details are title, author, language (Mon, Burmese or English) and year. They are kept with the document for the next export. Plain text has neither.

- **Expect 4 to 12 seconds a page** on an M4. You can pause, close the browser, or stop the program: it continues where it was.
- **Your files stay on your computer**, in `library/`. Git ignores this folder. Delete a document on the first screen to remove it.
- **Text and tables are exported.** Photos and columns of the original are not. A table shows as a table: click a cell to correct it, or use *Edit as text* to add and remove rows (`| cell | cell |`, one line for each row).
- **Without a model of your own** in `runs/`, it uses the published one and downloads it the first time (1.4 GB).
- **Not for training:** corrections made here stay in the document. To collect training pages, use [`./mon feedback`](#6-correct-mistakes-and-train-on-them).

To translate the screen into another language, copy one block in [`monocr/web/words.js`](monocr/web/words.js).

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
| `input/real/` | Test crops with their true text: `0001.png` and `0001.txt`. Crops named in `real_lines` in `config.toml` are for training instead | No |
| `input/pages/train/` | Real pages with their true text, for the last training stage | [Five pages](input/pages/README.md) |
| `input/pages/test/` | Real pages with their true text, for testing only | No |
| `input/feedback/` | Pages you corrected in [`./mon feedback`](#6-correct-mistakes-and-train-on-them). Made by the program | No |

The included text is small (about 23,000 characters). To add the Mon Wikipedia:

```bash
uv pip install --python .venv/bin/python pyarrow
.venv/bin/python scripts/get_wikipedia.py
```

On Linux without `uv`, install it with `.venv/bin/pip install pyarrow`.

Wikipedia text is under [CC BY-SA](https://creativecommons.org/licenses/by-sa/4.0/).

### 3. Train

Do every step for `line`. When the results are good, repeat steps 2 to 6 with `paragraph`, which continues from the best line model. To read whole pages, continue with [step 4](#4-train-on-whole-pages).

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

### 4. Train on whole pages

This needs a trained `paragraph` model and a GPU with about 40 GB. First download Burmese and English text for mixed-language pages, and more fonts. Then run `text` again to check the new fonts:

```bash
.venv/bin/python scripts/get_page_extras.py    # needs pyarrow, see step 2
./mon text
```

| | Command | What it does |
|---|---|---|
| 1 | `./mon render page` | Draws book, newspaper, magazine and grammar pages with one to three columns |
| 2 | `./mon train page` | Trains on them, mixed with lines and paragraphs. It needs the images of `render line` and `render paragraph` |
| 3 | `./mon eval page` | Measures the model on computer-made pages |
| 4 | `./mon render final` | Makes altered copies of each real page in `input/pages/train/`, of your corrected pages, and of the crops named in `real_lines` (`config.toml`), and mixes them with new computer-made pages |
| 5 | `./mon train final` | A short last stage on that mix |
| 6 | `./mon eval pages` | Tests on your pages in `input/pages/test/` |

For version 3, stage `page` took about 2 hours and stage `final` about 30 minutes on an A100. Version 5, which continues from version 4, took about 4 hours, most of it on an A100, for 44,586 images. If memory runs out, lower `batch_tokens` in `config.toml`.

Before you train on your own pages, check that each text file matches its picture. Text that differs from the picture teaches the model mistakes: 14 pages of one dictionary, with `ရှ။` where the print has `ရှု။`, were enough to make a trial version write it wrong on other pages.

### 5. Use your model

```bash
./mon app                 # everything in the browser, see above
./mon page page1.png      # read whole pages into output/*.txt; a page that repeats in a loop is read again in halves
./mon pdf book.pdf        # read a book into output/books/
./mon ocr image.png       # read a line or a paragraph
./mon merge final         # write a full model to runs/final/merged
```

The merged model also works with the standalone script: `python mon_ocr.py --page --model runs/final/merged page1.png`

#### Read a book

```bash
brew install poppler                    # once: the tools that open a PDF
./mon pdf book.pdf --pages 1-30         # try some pages first
./mon pdf book.pdf                      # then the rest: pages that were read are not read again
```

The text of each page goes to `output/books/book/page0001.txt`, and all pages together to `output/books/book.txt`.

- **Headers, footers and page numbers are left out.** The program compares the edges of each page with the pages around it, and cuts off lines that come back. Use `--keep-margins` to read them too. Look at a few pages: a header that is printed only once, or that moves a lot in an old scan, can stay in the text.
- **Speed follows your computer.** It starts with 4 pages at once, goes to 8 if that is faster, and goes back when the memory is full. Expect 4 to 12 seconds a page on an M4, and more for bad scans.
- **On a Mac, pages are read with [MLX](https://github.com/ml-explore/mlx),** about three times as fast as before with the same text. The first reading with a new model takes a minute longer, because the model is converted into `work/mlx/`. `[read]` in `config.toml` has the settings: `bits = 4` is faster still, with a few more errors. If you installed this project before MLX was added, run `./setup.sh` again.
- **Stop with Ctrl-C** at any time. The same command continues.
- **Your corrections are used.** Pages that you marked as correct in `./mon feedback` are taken from there and not read again.
- **Skipped text is looked for.** When the PDF holds text, even in an old font, its length is compared with what was read. Pages that differ, or that repeat in a loop, are read again in two halves. On old paper, print that shines through from the other side is removed first. The ones that still look wrong are listed at the end. For scanned books only loops can be found.

Every page is read as a picture, also in Unicode PDFs, because their hidden text often has stacked letters missing.

### 6. Correct mistakes and train on them

```bash
./mon page page1.png page2.png   # read some pages
./mon blocks                     # find the paragraphs in the pictures, about 11 seconds a page on an M4
./mon feedback                   # compare and correct them in the browser
```

`./mon feedback` shows each page next to the text that was read from it. Every paragraph is a numbered block with the same number in the picture. Click a block to see where it belongs, and click its text to correct it. There are no blank lines to type: press Enter twice to split a block, and Backspace at its start to join it with the one before. An orange **+** in the picture marks text that the model probably skipped.

Press **Mark page as correct** when all of the page matches the picture. Your changes are saved while you type, but only pages marked as correct are used, because one wrong line on a page teaches the model that mistake. Mark pages without any mistake too.

- **Where it goes:** `input/feedback/`. Git ignores this folder, and nothing leaves your computer. There is no other copy, so back it up.
- **What it is used for:** four of every five checked pages are for training. The fifth is for testing only, to show whether the next model really improved.
- **Train:** `./mon render final` adds the training pages to the mix, then run `./mon train final`. Pages that contain the text of a test image are left out. `feedback` in `config.toml` limits how much of the mix they fill.
- **Measure:** `./mon eval feedback` before and after training.
- **Look at the mistakes:** `./mon feedback --report` lists the ones that come back most often.

In print, Mon `ၚ်` and Burmese `င်` look the same. The page underlines the Burmese one, so that you can see which letter the text has.

## Settings

All settings are in [`config.toml`](config.toml). The settings of the published model are in [`configs/published.toml`](configs/published.toml).

You cannot reproduce the published model exactly from this repository. Versions 4 and 5 were also trained on corrected pages, and version 5 on four books, that may not be shared. All versions used eight fonts that are not included, because their license does not clearly allow sharing, their Wikipedia text was prepared slightly differently, and `get_page_extras.py` downloads similar but not identical fonts for the English words. The real training pages and their labels are the same.

## Spelling in the output

- `င` is mostly written as `ၚ`, because fonts draw `င်` and `ၚ်` the same. With a tone mark (`င့်`, `င်း`) the word is Burmese, so there it is always `င`.
- In words that are clearly Burmese, Mon letters become the Burmese ones: `သၚ်တို့` → `သင်တို့`, `ပြုလီုသဖြင့်` → `ပြုလိုသဖြင့်`. Each word is judged by how often its syllables are found in Mon and in Burmese text, together with its neighbours. A single unclear word stays as it was read. `mon_ocr.py` does not have this rule.
- A space is added where Mon or Burmese letters touch a bracket or an English word: `မန်(Mon)ဂှ်` becomes `မန် (Mon) ဂှ်`.
- The marks of a syllable have one order: `စှော်` is စ ှ ေ ာ ်, with the asat last, and `ရှ်ေ` is ရ ှ ် ေ, with the asat before the `ေ`, because there is no `ာ`. Pages that `./mon app` read before are changed when they are opened.
- Look-alikes `ဝ` (letter) and `၀` (digit) are chosen from their neighbours.
- Line breaks inside a paragraph are mostly not kept.

## Problems

| Message | What to do |
|---|---|
| `Out of GPU memory` | Close other apps and run again. If it happens again, lower `batch` (for pages: `batch_tokens`) in `config.toml` and use `--restart` |
| `loss is no longer a number` | Set `dtype = "float32"` in `config.toml` |
| `FriBiDi not found` | Run `brew install fribidi`, and always start with `./mon` |
| Training would take too long | Lower `train` in `[line.render]`, then run `render` and `bench` again |

## Project layout

```
mon_ocr.py       standalone reader for the trained model
mon, setup.sh    command entry point and Mac installer
config.toml      settings
monocr/          text rules, image rendering, training, evaluation, books, feedback, browser app
docs/            how the code is organized: architecture.md
scripts/         downloads of training text and fonts
tests/           unit tests: .venv/bin/python -m unittest
input/           your text, fonts, real images, pages and corrections
library/         your documents in ./mon app
work/, runs/     created files: images and reports, trained models
```

[docs/architecture.md](docs/architecture.md) explains each part and how data moves between them ([Burmese](docs/architecture.my.md)).

## Contributing

Testing, corrections and code are welcome. See [CONTRIBUTING.md](CONTRIBUTING.md).

## License

- **Code:** [Apache License 2.0](LICENSE). See [NOTICE](NOTICE) for adapted code.
- **Text:** `input/text/MonText4OCR.txt` is shared with permission. It is not covered by the Apache License.
- **Pages:** the pages in `input/pages/train/` belong to their authors and publishers. They are not covered by the Apache License. See [input/pages](input/pages/README.md).
- **Fonts:** SIL Open Font License 1.1. See [input/fonts](input/fonts/README.md).
- **Models:** Surya OCR 2.5 and every model fine-tuned from it are under Datalab's [modified OpenRAIL-M license](https://huggingface.co/datalab-to/surya-ocr-2.5/blob/main/LICENSE), not the Apache License. They are free for research, personal use, and organizations under $5 million in revenue and funding, and may not be used to compete with Datalab. Read the license for the exact terms.

This project is not affiliated with or endorsed by Datalab.
