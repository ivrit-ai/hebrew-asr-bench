# Example lines of the OCR page

Each example is a JSON file and an image next to it. Up to three; the section is hidden when there are none.

```json
{
  "title": "...", "title_en": "...",
  "image": "line-1.png",
  "image_license": "...", "image_license_en": "...",
  "reference": "the correct text",
  "outputs": {"<model key in results/ocr/summary.json>": "what the model returned"}
}
```

- One line only, never a whole page.
- Check that the writer gave consent and that the line has no names or other personal details, in the image and in the text.
- A person approves every image by eye before it is committed.
- Copy the outputs from the run whose results are on the page.
