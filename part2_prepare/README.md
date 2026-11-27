# Часть 2. Подготовка данных
Из корня проекта после установки requirements.txt:

```bash
python -m part2_prepare.app.cli prepare --path data/input/images --ext png --output data/output/png.npy
python -m part2_prepare.app.cli prepare --path data/input/images --ext png jpg --size 48 --output data/output/all.npy
python -m part2_prepare.app.cli prepare --path data/input --ext csv --output data/output/csv.npy
python -m part2_prepare.app.cli doctor
```
Изображения приводятся к RGB и единому размеру, нормализуются делением на 255. CSV должен иметь заголовок и числовые столбцы одинаковой ширины; все столбцы масштабируются min-max. Изображения и CSV обрабатываются отдельными вызовами. DATA_PATH, OUTPUT_DIR, LOG_LEVEL задаются окружением; CLI имеет приоритет. .env.example — образец, переменные экспортируются вручную. CUDA проверяется по наличию NVIDIA-драйвера, а не запуском CUDA-ядра.
