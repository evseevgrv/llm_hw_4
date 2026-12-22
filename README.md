# ДЗ 4. DPO и GRPO на Qwen3.5-0.8B

Евсеев Григорий Владимирович, группа М05-604б.

[Отчет](report.md) · [Результаты экспериментов](experiments.csv) · [Кривая награды](reward_curve.png)

Из 300 задач dev базовая модель решила 147 (49,0%), DPO — 168 (56,0%), GRPO — 149 (49,7%). Для каждого метода выделено по 2 000 генераций. В абляции DPO с β = 0,3 использованы те же пары.

## Готовые адаптеры

Для проверки без обучения скачайте [DPO, β = 0,1](https://github.com/evseevgrv/llm_hw_4/releases/download/v1.0.0/dpo.zip) и [GRPO](https://github.com/evseevgrv/llm_hw_4/releases/download/v1.0.0/grpo.zip). В [релизе](https://github.com/evseevgrv/llm_hw_4/releases/tag/v1.0.0) указаны контрольные суммы. Распакуйте архивы в корне репозитория.

```bash
release=https://github.com/evseevgrv/llm_hw_4/releases/download/v1.0.0
curl -fL "$release/dpo.zip" -o dpo.zip
curl -fL "$release/grpo.zip" -o grpo.zip
unzip dpo.zip
unzip grpo.zip
```

После [установки библиотек и загрузки данных](#установка-и-данные) перейдите к разделу [Генерация и проверка](#генерация-и-проверка).

## Запуск в Colab

Откройте [colab.ipynb](colab.ipynb) в VS Code, выберите ядро Colab с GPU T4 и выполните ячейки по порядку. Ноутбук скачивает код и данные, проверяет контрольные суммы и сохраняет результаты в `/content/hw4_results.zip`. Архив можно скачать в панели Colab после DPO, после GRPO и в конце работы. Для продолжения на другом сервере загрузите его в `/content` перед запуском ячеек.

## Установка и данные

Для запуска скриптов нужны Python 3.13 и GPU с CUDA. Выполняйте команды в корне репозитория. Если файлы курса уже находятся в соседнем каталоге `../data`, после установки библиотек достаточно создать ссылку `ln -s ../data data` и пропустить загрузку.

```bash
python -m pip install -r requirements.txt
mkdir -p data
course=https://raw.githubusercontent.com/Dustin-RS/LLM_MIPT/6bd8165e1b533c07225363bdc9271e70e660ed25/homeworks/hw04_dpo_grpo
for split in train dev test_inputs; do
    curl -fL "$course/data/$split.jsonl" -o "data/$split.jsonl"
done
```

## Обучение и оценка

Полный запуск выполняет все этапы по порядку. При повторном запуске он использует готовые результаты из `runs/` и `adapters/`. Этап `test` заново генерирует все три файла ответов и заменяет их в корне проекта. Для нового эксперимента с другими настройками используйте чистый каталог проекта.

```bash
python run.py all
```

Можно запускать этапы отдельно.

```bash
python run.py base
python run.py dpo
python run.py grpo
python run.py test
```

Этап `base` оценивает исходную модель на dev. Этап `dpo` собирает пары и обучает две LoRA с разными β. Этап `grpo` обучает отдельную LoRA на исходной модели и оценивает ее на dev. Этап `test` строит `experiments.csv` и `reward_curve.png` по сохраненным результатам и получает ответы на тест.

Если нужно выполнить только сбор пар или обучение конкретного адаптера, используйте соответствующую команду. Обе версии DPO читают один и тот же файл `runs/pairs.json`.

```bash
python collect_pairs.py
python train.py dpo
python train.py dpo_beta
python train.py grpo
```

## Генерация и проверка

В `--adapter` передается каталог адаптера, идентификатор на Hugging Face Hub или `none` для базовой модели. Все три модели используют одинаковый промпт и жадное декодирование с ограничением формата. Лимит составляет 256 новых токенов. В `common.py` задан один пример из train для обучения. На dev и тесте для всех моделей добавлены еще три примера из той же тренировочной выборки.

Если за 244 новых токена модель еще не вывела `####`, обработчик `FinalLine` в `predict.py` отводит два следующих токена под перенос строки и `####`. На завершение ответа остается до десяти токенов. Модель сама выбирает число. Это правило действует для всех моделей только при оценке. В файл записывается полный текст генерации, а число из него извлекает `score.py`.

```bash
python predict.py --adapter none --input data/test_inputs.jsonl --output test_answers_base.jsonl
python predict.py --adapter adapters/dpo --input data/test_inputs.jsonl --output test_answers_dpo.jsonl
python predict.py --adapter adapters/grpo --input data/test_inputs.jsonl --output test_answers_grpo.jsonl
```

При повторном запуске на случайной подвыборке из 64 задач на T4 совпали 61 числовой ответ DPO и 64 ответа GRPO. При изменении состава батча отдельные ответы могут меняться даже при жадной генерации в FP16.

Для проверки на dev с готовыми адаптерами получите ответы на 300 задачах. Если уже прошли этапы обучения, файлы в `runs/` готовы.

```bash
python predict.py --adapter none --input data/dev.jsonl --output runs/dev_base.jsonl
python predict.py --adapter adapters/dpo --input data/dev.jsonl --output runs/dev_dpo.jsonl
python predict.py --adapter adapters/grpo --input data/dev.jsonl --output runs/dev_grpo.jsonl
```

Точность и точный двусторонний тест Макнемара считает скрипт курса.

```bash
python score.py --pred runs/dev_dpo.jsonl --ref data/dev.jsonl --base runs/dev_base.jsonl
python score.py --pred runs/dev_grpo.jsonl --ref data/dev.jsonl --base runs/dev_base.jsonl
python score.py --pred runs/dev_grpo.jsonl --ref data/dev.jsonl --base runs/dev_dpo.jsonl
```

После обучения обеих версий DPO можно отдельно проверить эффект изменения β.

```bash
python score.py --pred runs/dev_dpo_beta.jsonl --ref data/dev.jsonl --base runs/dev_dpo.jsonl
```
