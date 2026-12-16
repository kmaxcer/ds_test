```bash
python -m pip install -r requirements.txt
python solve.py data --out run
python -m unittest discover -s tests -v
```
Контроль качества на тесте: Macro-F1 = 0.92698 (Goods 0.953, Realty 0.952, Services 0.857, Transport 0.946).

Пример ошибки: последняя цена иногда принадлежала продавцу. Поэтому стали оценивать кандидатов и поощрять только последнее разумное предложение покупателя.
