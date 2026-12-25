# Sample dataset rows

Four public-domain prose extracts included only to show the JSONL format. The
authors died more than 100 years ago and all works were published before 1929.

| id | author | work | date | source |
| --- | --- | --- | --- | --- |
| example-train-01 | Charles Darwin (d. 1882) | *On the Origin of Species* | 1859-11-24 | [Project Gutenberg #1228](https://www.gutenberg.org/ebooks/1228) ([text](https://www.gutenberg.org/cache/epub/1228/pg1228.txt)) |
| example-train-02 | Henry David Thoreau (d. 1862) | *Walden* | 1854-08-09 | [Project Gutenberg #205](https://www.gutenberg.org/ebooks/205) ([text](https://www.gutenberg.org/cache/epub/205/pg205.txt)) |
| example-train-03 | Adam Smith (d. 1790) | *An Inquiry into the Nature and Causes of the Wealth of Nations*, Book I, Chapter I | 1776-03-09 | [Project Gutenberg #3300](https://www.gutenberg.org/ebooks/3300) ([text](https://www.gutenberg.org/cache/epub/3300/pg3300.txt)) |
| example-val-01 | Alexander Hamilton (d. 1804) | *The Federalist No. 1* | 1787-10-27 | [Project Gutenberg #1404](https://www.gutenberg.org/ebooks/1404) ([text](https://www.gutenberg.org/cache/epub/1404/pg1404.txt)) |

`sft_train.jsonl` holds the three training rows and `sft_val.jsonl` holds the
single validation row. Each extract is verbatim from the linked Project
Gutenberg text with only hard line wraps inside paragraphs unwrapped.
