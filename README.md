# English to Urdu Translation

Fine-tune Helsinki-NLP `opus-mt-en-ur` for English→Urdu translation, with beam search and a BLEU eval cell.

## Result

The notebook contains BLEU code. The saved outputs do **not** include a BLEU score. This README does not invent one.

## What it does

1. Load a parallel English–Urdu CSV.
2. Tokenize with the Marian tokenizer.
3. Fine-tune the OPUS-MT Transformer.
4. Decode with beam search.
5. Score with sacreBLEU when the eval cell is run.

## Run

```powershell
git clone https://github.com/saadamir1/english-urdu-neural-translation.git
cd english-urdu-neural-translation
pip install -r requirements.txt
```

Open `english-urdu-neural-translation.ipynb`. CSV columns: `english`, `urdu`.

## Limits

- No saved BLEU number in the current notebook outputs.
- No hosted demo.

## License

MIT.
