# Architecture

[မြန်မာဘာသာ](architecture.my.md)

Mon OCR is one command-line program. It draws Mon text as images, trains Surya OCR 2.5 on them, and reads images with the result. There is no database, and the only servers are the small ones that show `./mon app` and `./mon feedback` in your own browser. The parts pass data to each other as files in folders, so each step can run on its own and run again.

## Overview

```mermaid
flowchart TB
    cli["./mon → __main__.py"]
    subgraph make["1. Make data"]
        prepare["prepare.py<br>render.py<br>render_page.py"]
    end
    subgraph train["2. Train"]
        trainer["bench.py<br>train.py"]
    end
    subgraph use["3. Measure and read"]
        reader["evaluate.py<br>read_page.py<br>read_pdf.py, margins.py"]
    end
    subgraph fix["4. Correct"]
        feedback["blocks.py<br>feedback.py<br>feedback.html"]
    end
    subgraph whole["For users"]
        appbox["app.py, web/<br>library.py, reading.py<br>export.py"]
    end
    shared["Shared: model.py, mlx_reader.py, data.py, kernel.py, text.py, language.py, config.py, config.toml"]
    base["Surya OCR 2.5 + Mon LoRA adapter"]
    cli --> make & train & use & fix & whole
    whole -- "reads with read_pdf.py" --> use
    make -- "work/images" --> train
    train -- "runs/STAGE/best" --> use
    use -- "output" --> fix
    fix -- "input/feedback" --> make
    make & train & use & fix --> shared --> base
```

## Code

| File | What it does | Command |
|---|---|---|
| `prepare.py` | Cleans the text, splits it into train, val and test, checks the fonts | `./mon text` |
| `render.py` | Draws lines and paragraphs, then adds dirt and blur | `./mon render line`, `paragraph` |
| `render_page.py` | Draws whole pages, and makes altered copies of real ones | `./mon render page`, `final` |
| `bench.py` | Finds the fastest settings on this machine | `./mon bench` |
| `train.py` | Trains, and continues after a stop | `./mon train` |
| `evaluate.py` | Measures errors, reads crops, merges the adapter into a full model | `./mon eval`, `ocr`, `merge` |
| `read_page.py` | Reads whole pages into `.txt` files | `./mon page` |
| `read_pdf.py` | Reads a book page by page, and checks the result | `./mon pdf` |
| `margins.py` | Finds headers, footers and page numbers in the pictures of the pages | `./mon pdf` |
| `blocks.py` | Finds where each paragraph is on a page | `./mon blocks` |
| `feedback.py`, `feedback.html` | Show each page next to what was read, and keep the corrections | `./mon feedback` |
| `app.py`, `web/` | The server and the screens for users: add files, choose pages, correct, export | `./mon app` |
| `library.py` | Keeps the documents of the app: files, chosen pages, texts | `./mon app` |
| `reading.py` | Reads the documents in the background, with the code of `read_pdf.py` | `./mon app` |
| `export.py` | Writes plain text, Word, EPUB and PDF | `./mon app` |
| `status.py`, `doctor.py` | Show what is done; check the machine | `./mon status`, `doctor` |
| `text.py` | Mon spelling rules and syllable breaks | shared |
| `language.py`, `syllables.json` | Tells Mon from Burmese words, and gives Burmese words their own letters | shared |
| `data.py` | Image sizes and batches | shared |
| `model.py` | Loads Surya with an adapter, and reads images | shared |
| `mlx_reader.py` | Reads images with MLX, Apple's library for the GPU of a Mac. Only for reading, not for training | shared |
| `kernel.py` | One calculation of Surya, rewritten for Apple's GPU | shared |
| `config.py`, `shaping.py` | Folders and settings; check that stacked letters are drawn correctly | shared |

`mon_ocr.py` is separate on purpose. It reads images with the published model and needs nothing else from this repository.

## Folders

| Folder | Content | In Git |
|---|---|---|
| `input/` | Your text, fonts, images, pages and corrections | Only files that may be shared |
| `work/` | Images and reports. They can be made again | No |
| `runs/` | Trained adapters | No |
| `output/` | Text that was read from pages | No |
| `library/` | Documents of `./mon app`: files, page pictures, texts | No |
| `tests/` | Tests of the text rules, the kernel, batching, drawing, reading, pages and feedback | Yes |

## Training

```mermaid
flowchart LR
    line["1. line<br>drawn lines"] --> paragraph["2. paragraph<br>drawn paragraphs + lines"]
    paragraph --> page["3. page<br>drawn pages + lines + paragraphs"]
    page --> final["4. final<br>copies of real pages + drawn images"]
```

Each stage starts from the `best` adapter of the stage before it. Inside a stage:

1. The model gets an image with its true text, written the way Surya writes it: `<p>text</p>`.
2. Only the small LoRA adapter changes. Surya itself stays as it is.
3. Every few hundred steps the model reads images it has not seen. The adapter with the fewest errors goes to `best/`.
4. The newest state goes to `last/`, so the same command continues after a stop.

## Reading a page

`./mon page page1.png` does this:

1. It loads Surya with the adapter of the newest trained stage. `--with` chooses another one.
2. It enlarges a small image to about 2 million pixels.
3. The model reads the whole page at once and decides the order of the columns itself.
4. The output becomes plain text and goes through the rules in `text.py`. A table becomes a paragraph with one line for each row: `| cell | cell |` (`html_tables`).
5. If the answer repeats itself or never ends, the page is read again in two halves, as in a book. `./mon eval pages` and `./mon eval feedback` read the same way (`read_whole`).
6. The text is saved in `output/`. If the halves did not help, the command prints a warning.

## Reading a book

`./mon pdf book.pdf` works on 64 pages at a time:

1. `margins.py` draws the pages small and compares the lines at their edges with up to six pages before and after. A line whose picture comes back on two of them is a header or footer. So is a page number that half of them have at the same height. One match is not enough, because verses can repeat.
2. Pages that a person marked as correct in `./mon feedback` are taken from there, if the picture is the same.
3. The rest is drawn at 2 million pixels, cut to the part between header and footer, and read. The number of pages at once follows the measured speed and the memory (`Pace`).
4. Each page is saved at once, with a record in `pages.json`, so a new start continues.
5. The number of characters is compared with the text inside the PDF. That text can be in an old font: only its length counts, relative to the other pages of the book. If it varies too much, as in poor hidden text of a scan, it is not used.
6. A page that is more than 4% off, or that repeats, is read again in two halves. If it repeated, print that shines through from the other side of the paper is removed first. The new text is kept only if it is better. The first one stays in `first_read/`.
7. At the end, headers that are still in the text are left out of `NAME.txt`, by comparing first and last lines.

## Reading fast on a Mac

`evaluate.load` returns the model for every command that reads. On a Mac with Apple Silicon this is an `MlxModel` from `mlx_reader.py`:

1. The first time, the adapter is merged into Surya and the language model is stored with 8 bits a weight in `work/mlx/`. This takes about a minute. The name contains a checksum of the adapter, so a new adapter is converted again by itself.
2. The images are looked at one by one. Then all answers are written together, one token for each page at a time.
3. A page that is finished leaves the batch, so the others get faster.

`generate` in `model.py` gives the same kind of answer with both libraries, so nothing else depends on the choice. `engine` in `[read]` of `config.toml` can force `torch`, which is also used on Linux. Then the model is loaded in half precision with the adapter merged into it.

## Corrections

```mermaid
flowchart LR
    read["./mon page<br>output/"] --> check["./mon feedback<br>a person corrects the text"]
    check --> store["input/feedback/<br>NAME.png, .txt, .json"]
    store -- "4 of 5 checked pages" --> final["./mon render final<br>./mon train final"]
    store -- "every 5th" --> measure["./mon eval feedback"]
    final --> read
```

Each corrected page is three files with the same name:

| File | Content |
|---|---|
| `NAME.png` or `.jpg` | A copy of the page image, so that the pair stays complete when the original moves |
| `NAME.txt` | The corrected text |
| `NAME.json` | What the model had read, which model it was, `places` (label and boxes of each paragraph), `status` (`draft` or `checked`) and `use` (`train` or `test`) |

`history.jsonl` in the same folder keeps every checked version of a text, because Git does not.

1. The program finds the image of a text through `output/sources.json`, which `./mon page` writes. Without it, it looks for an image with the same name next to the text or in `input/pages/`.
2. A page is recognized by the content of its image, so reading it again does not ask for the same correction twice.
3. `./mon blocks` asks the model for the layout of each page: a box, a label and a rough character count for each block, but no text. The answers are kept in `work/blocks/`. `match` in `blocks.py` compares these counts (for long blocks the size of the box, because the model counts those badly) with the lengths of the paragraphs, both in reading order, to find which paragraph is in which box. A box that no paragraph belongs to is shown as text that may have been skipped.
4. When a person splits, joins or moves blocks, the boxes go with the text and are saved in `places`.
5. Drafts are never used. A page becomes training or test material when a person marks it as correct.
6. Before training, the text is compared with all test material, in pieces of 12 letters. If half of a test text is found in a page, the page is left out. This also works when the two are different scans.
7. The browser page answers only to this computer, and other websites cannot send it anything.

## The app

```mermaid
flowchart LR
    files["PDF, PNG, JPEG"] --> library["library.py<br>library/ID/"]
    library -- "pages without text" --> reading["reading.py<br>one background thread"]
    reading -- "text, then boxes" --> library
    library <--> screen["app.py + web/<br>choose, correct"]
    library --> export["export.py<br>.txt .docx .epub .pdf"]
```

1. A page is known by its file and its number (`f1-0003`). Choosing other pages later changes only which ones are shown, so finished work is never lost.
2. There is no queue. The background thread looks in the library for the next page without text. This makes pausing, continuing, adding pages and reading one page again the same thing.
3. Pages of a PDF go through the same steps as in `./mon pdf`: headers are cut off, and pages with a loop or an odd length are read again. Pictures and turned pages are read whole.
4. If a group of pages fails, its pages are tried one by one, so a damaged page does not stop a book. Only a full memory stops the reading.
5. When all text is ready, the model finds the boxes of the paragraphs. They are added to the screen without touching what was typed meanwhile.
6. A block that the user draws goes before everything else: only that part of the page is cut out and read, between two groups of pages if a book is being read. On a page without text, this replaces the reading of the whole page.
7. The text is kept as the user types it. The spelling rules were already applied when it was read.
8. `export.py` needs no new library. Word and EPUB files are zipped XML. The PDF is written directly, because Mon letters must be shaped (HarfBuzz) and because each line also stores its real letters, so that search and copy work. A paragraph in which every line looks like `| cell | cell |` becomes a real table (`table_rows` in `text.py`, `tableRows` in `web/app.js`).
   The cover and the details of the book are kept in `document.json` (`Library.about`), and the user's own picture in `cover.jpg`. EPUB has a place for all of them. Word has none for the year, so it is a custom property named `Year`. In a PDF they are in the document information and in XMP.
9. Bold and italic are kept inside the text of a page as `<b>...</b>`, `<i>...</i>` and `<b><i>...</i></b>` (`styled` and `marked` in `text.py`, `pieces` and `markup` in `web/app.js`). Searching, plain text and the table of contents use the text without them. Our fonts have no bold or italic Mon letters, so the PDF draws a thin line around each letter or slants it, as browsers and Word do.
10. All words on the screen are in `web/words.js`, one block for each language. Colors and sizes are named at the top of `web/app.css`.

`library/` is separate from `output/` and `input/feedback/` on purpose: documents of users are never training material.

## Design choices

| Choice | Why | Cost |
|---|---|---|
| Train a LoRA adapter, not the whole model | Each version is about 107 MB, and training needs less memory | Reading always needs Surya too, unless the adapter is merged |
| Train mostly on drawn images | The true text is known, and there is no limit to the number | Weaker on old scans that look unlike the drawings |
| Read a page in one pass | Little code, and the model handles columns | Skipped text is only found in PDFs that hold text, by its length |
| Find headers by comparing pages, not with the model's layout answer | Takes a fraction of a second a page instead of 11 seconds, and also finds the header of a book the model has not seen | A header that is printed once is not found |
| Decide Mon or Burmese by rule, after reading | Can be checked and corrected without training | Unclear single words stay as they were read |
| Keep tables as `| cell | cell |` lines in the text | One text file still holds the whole page, people can correct it by hand, and the errors are measured the same way as before | No joined cells, and no line breaks inside a cell |
| Four stages | Each can be checked alone, and training goes from easy to hard | They must run in order |
| Read with MLX on a Mac, train with torch | Several times as fast, with as few errors on the test pages | Thirty more libraries on the Mac, and a converted copy of the model (800 MB) |
| Fixed library versions | `kernel.py` replaces an internal part of transformers 5.17.0 | Every upgrade needs new checks |

## Decision: corrections are whole pages in a local browser page

**Status:** accepted, 2026-12-26

Checking the output turns up a few mistakes per page. They should be collected now and used in a later training.

| Option | Result |
|---|---|
| Edit the files in `output/` directly | No new code, but reading a page again overwrites the corrections, and nothing records which pages were finished |
| A list of wrong and right words | Quick to write, but the model learns from images with their full text, so it cannot be trained on |
| An online form or a spreadsheet | Works from any computer, but uploads book pages whose rights are not ours |
| **A page in the browser, on this computer, that saves image and text pairs** | The result has the form that `./mon render final` already uses. No account and no new library |

What follows from it:

- A page has to be right from top to bottom before it counts. Long pages take more work.
- Test pages collected this way come from the same books as the training pages. `./mon eval pages` stays the measure for other material.
- The corrections exist only in `input/feedback/`. They need a backup of their own.
- To revisit: training on single paragraphs. `places` already holds what is needed to cut them out of the page.

## Decision: one codebase

**Status:** accepted, 2026-12-25

The first version was written on a Mac without Git, and this repository began as a cleaned copy of it. The two then changed separately: whole-page training existed only here, and one spelling fix existed only on the Mac.

| Option | Result |
|---|---|
| Keep two copies and carry changes over by hand | No work now, but changes get lost, as had already happened |
| Make the Mac version the main one | Loses whole-page training and page tests |
| **Make this repository the main one, and the Mac folder a clone of it** | One history. Mac-only changes were moved here first |

What follows from it:

- Every change is a commit here. Pull before you start, and push when you finish.
- Private data stays in the same folder on the Mac, and `.gitignore` keeps it out of Git.
- Messages and comments in the code are in English.
