# Отчёт по лабораторной работе

## Тема

Архитектура Transformer. Обучение генеративного трансформера GPT.

## Выполненные пункты

1. Использован датасет TinyStories:
   - `TinyStories-train.txt` для обучения;
   - `TinyStories-valid.txt` для проверки и инференса.
2. Выполнена предобработка:
   - текст разбивается на отдельные истории по маркеру `<|endoftext|>`;
   - каждая история делится на начало `prefix` и продолжение `continuation`;
   - используется символьная токенизация;
   - токены нумеруются через словарь `stoi`;
   - в батчах применяется padding до длины максимальной последовательности.
3. Реализована decoder-only GPT модель на PyTorch без `nn.Transformer`.
4. Выполнено обучение и инференс на validation-примерах.

## Архитектура модели

Модель `TinyGPT` состоит из:

- `nn.Embedding` для токенов;
- `nn.Embedding` для позиций;
- нескольких `DecoderBlock`;
- финального `LayerNorm`;
- линейной language modeling head.

Каждый `DecoderBlock` содержит:

- masked causal self-attention;
- residual connection;
- `LayerNorm`;
- feed-forward MLP;
- dropout.

Самовнимание реализовано вручную в классе `CausalSelfAttention`. Для запрета доступа к будущим токенам используется нижнетреугольная causal mask.

## Проверочный запуск

Команда:

```powershell
python gpt_tinystories_lab.py --quick
```

Фактический результат в текущем окружении:

```text
Loaded 128 train stories and 8 valid stories. Vocabulary size: 66 characters.
Training on cpu. Model parameters: 118,784
epoch 01 | train loss 3.9667 | valid loss 3.7820 | 0.8s
Saved checkpoint to artifacts\tiny_gpt_checkpoint.pt
```

Пример инференса:

```text
Prompt: Once upon a time, in a big forest, there lived a rhinoceros named Roxy.
Generated: Once upon a time, in a big forest, there lived a rhinoceros named Roxy...
```

Качество генерации после одного quick-epoch низкое, что ожидаемо для маленького CPU-прогона. Критерий лабораторной выполняется: обучение проходит без ошибок, модель генерирует продолжение авторегрессионно.

## Основные файлы

- `gpt_tinystories_lab.py` — весь код лабораторной работы.
- `requirements.txt` — зависимости.
- `README.md` — инструкции по запуску.
