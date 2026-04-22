# Лабораторная работа: GPT decoder-only на TinyStories

Проект выполняет требования лабораторной работы:

- загружает обучающую и тестовую части TinyStories с Hugging Face;
- токенизирует текст, нумерует токены и делит истории на начало и продолжение;
- делает padding батчей;
- реализует decoder-only GPT на PyTorch без `nn.Transformer`;
- обучает модель и генерирует продолжение для примеров из validation split и собственных prompts.

## Запуск

Установить зависимость:

```powershell
pip install -r requirements.txt
```

Быстрый тест на небольшом фрагменте датасета:

```powershell
python gpt_tinystories_lab.py --quick
```

Более полноценный запуск:

```powershell
python gpt_tinystories_lab.py --epochs 5 --max-train-stories 3000 --max-valid-stories 100
```

Собственный prompt:

```powershell
python gpt_tinystories_lab.py --quick --prompt "Once upon a time, a small robot"
```

Если интернет недоступен, скрипт автоматически использует встроенный мини-набор историй. Для принудительного offline-режима:

```powershell
python gpt_tinystories_lab.py --no-download --quick
```

## Что смотреть в коде

- `CharTokenizer` — токенизация и нумерация символов.
- `StoryDataset` и `collate_batch` — формирование пар `input -> target` и padding.
- `CausalSelfAttention` — маскированное самовнимание, запрещающее смотреть в будущие токены.
- `DecoderBlock` — один блок decoder-only Transformer.
- `TinyGPT` — стек декодеров и language modeling head.
- `generate` — autoregressive inference по началу истории.

После обучения checkpoint сохраняется в `artifacts/tiny_gpt_checkpoint.pt`.
