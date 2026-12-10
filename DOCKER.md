# Запуск Docker: интерфейс и CLI

Команды выполняются из корня проекта в Bash. На компьютере должен быть запущен Docker.

## Быстрый старт (4 шага)

1. **Собрать образ** — один раз:

   ```bash
   docker build -t stego:light .                     # только LSB, без нейросетей
   docker build -f Dockerfile.cuda -t stego:heavy .  # LF-VSN и SteganoGAN
   ```

2. **Скачать веса** (для тяжёлого образа) — файлы с Google Drive по ссылкам из
   [stego/engines/lfvsn/weights/README.md](stego/engines/lfvsn/weights/README.md) и
   [stego/engines/steganogan/weights/README.md](stego/engines/steganogan/weights/README.md)
   положить в папки `stego/engines/lfvsn/weights/` и `stego/engines/steganogan/weights/`.
   Веса в образ не входят — без этого шага нейросети работать не будут.

3. **Запустить интерфейс** и открыть <http://localhost:8502>:

   ```bash
   docker run --rm --gpus all -p 127.0.0.1:8502:8501 \
     -e LFVSN_WEIGHTS=/weights/lfvsn \
     -e STEGANOGAN_WEIGHTS=/weights/steganogan \
     -v "$PWD/stego/engines/lfvsn/weights:/weights/lfvsn:ro" \
     -v "$PWD/stego/engines/steganogan/weights:/weights/steganogan:ro" \
     stego:heavy
   ```

4. **Или запустить CLI** — примеры ниже в разделах «LSB», «LF-VSN», «SteganoGAN».

| Образ | Методы | Веса |
| --- | --- | --- |
| `stego:light` | LSB | Не нужны |
| `stego:heavy` | LSB, LF-VSN, SteganoGAN | Нужны для нейросетей |

## Подключение весов

**Веса не входят в образы. Их нужно скачать отдельно и подключать при запуске через `-v`.**
По умолчанию примеры ниже используют такие файлы на компьютере:

```text
stego/engines/lfvsn/weights/lfvsn_1video.pth   (или LF-VSN_1video_hiding_250k.pth — то же самое)
stego/engines/steganogan/weights/dense.steg
stego/engines/steganogan/weights/basic.steg
```

Чтобы прятать **несколько видео сразу**, скачайте ещё нужные файлы: `lfvsn_2video.pth`
(2 ролика), `lfvsn_3video.pth` (3) и так далее — все в ту же папку
`stego/engines/lfvsn/weights/`. Каждый файл ~30 МБ.
Ссылки для скачивания: [LF-VSN](stego/engines/lfvsn/weights/README.md),
[SteganoGAN](stego/engines/steganogan/weights/README.md).

В `-v "путь_на_компьютере:путь_в_контейнере:ro"` укажите свою папку слева.
Переменные `LFVSN_WEIGHTS` и `STEGANOGAN_WEIGHTS` задают путь **внутри контейнера**.
Суффикс `:ro` подключает веса только для чтения. Это одинаково для UI и CLI.

## Веб-интерфейс (UI)

Лёгкий образ — открыть <http://localhost:8501>:

```bash
docker run --rm -p 127.0.0.1:8501:8501 stego:light
```

Тяжёлый образ с NVIDIA GPU и весами — открыть <http://localhost:8502>:

```bash
docker run --rm --gpus all -p 127.0.0.1:8502:8501 \
  -e LFVSN_WEIGHTS=/weights/lfvsn \
  -e STEGANOGAN_WEIGHTS=/weights/steganogan \
  -v "$PWD/stego/engines/lfvsn/weights:/weights/lfvsn:ro" \
  -v "$PWD/stego/engines/steganogan/weights:/weights/steganogan:ro" \
  stego:heavy
```

`--gpus all` передаёт видеокарту контейнеру. Для запуска UI на CPU уберите этот флаг.
После изменения флага запустите новый контейнер; пересобирать образ не нужно.

Выберите метод и режим, загрузите контейнер и секрет, нажмите «Упаковать» и скачайте результат.
Для извлечения выберите тот же метод и загрузите полученный файл.
Число бит LSB и архитектура SteganoGAN должны совпадать с упаковкой.
Остановить интерфейс — `Ctrl+C` в терминале запуска.

## Командная строка (CLI)

Без команды образ запускает UI. Для CLI после имени образа укажите `stego` и команду.
Том `-v "$PWD:/data"` делает файлы текущей папки доступными внутри контейнера в `/data`;
результаты также сохраняются в эту папку.

### LSB: любой файл в видео

Пример с готовым видео из репозитория: проверка ёмкости, упаковка видео в видео и извлечение.

```bash
docker run --rm -v "$PWD:/data" stego:light \
  stego --browser-mp4 capacity /data/examples/secret.mp4

docker run --rm -v "$PWD:/data" stego:light \
  stego --browser-mp4 pack /data/examples/secret.mp4 /data/examples/secret.mp4 -o /data/stego.mp4

docker run --rm -v "$PWD:/data" stego:light \
  stego extract /data/stego.mp4 -o /data/recovered

cmp examples/secret.mp4 recovered/secret.mp4
```

`cmp` ничего не выводит, если файлы совпали. `stego.mp4` предназначен для просмотра в браузере.
Для прежнего формата уберите `--browser-mp4` и укажите выходной файл `.mkv`.

### LF-VSN: видео или изображение в видео

Положите `cover.mp4` и `secret.mp4` в текущую папку:

```bash
docker run --rm -v "$PWD:/data" \
  -e LFVSN_WEIGHTS=/weights/lfvsn \
  -v "$PWD/stego/engines/lfvsn/weights:/weights/lfvsn:ro" \
  stego:heavy stego --method lfvsn --device cpu \
  pack /data/cover.mp4 /data/secret.mp4 -o /data/stego.mkv

docker run --rm -v "$PWD:/data" \
  -e LFVSN_WEIGHTS=/weights/lfvsn \
  -v "$PWD/stego/engines/lfvsn/weights:/weights/lfvsn:ro" \
  stego:heavy stego --method lfvsn --device cpu \
  extract /data/stego.mkv -o /data/recovered
```

Носитель `stego.mkv` смотрите в VLC. Извлечённый секрет — `recovered/recovered_secret.mp4`;
восстановление приблизительное.

Для фотографии замените `/data/secret.mp4` на `/data/photo.jpg`, а выходной файл и файл
для извлечения — на `/data/stego.mp4`. Изображение встраивается один раз в отдельный кадр
без потерь; основное видео остаётся сжатым и проигрывается в браузере. При извлечении
получите `recovered/recovered_secret.png`. В UI формат MP4 для фотографии выбирается автоматически.

### LF-VSN: несколько видео в одном видео

Прячем **два** ролика в один контейнер (нужен скачанный `lfvsn_2video.pth`, шаг 2 быстрого
старта). Перечисляем оба секрета через пробел:

```bash
docker run --rm -v "$PWD:/data" \
  -e LFVSN_WEIGHTS=/weights/lfvsn \
  -v "$PWD/stego/engines/lfvsn/weights:/weights/lfvsn:ro" \
  stego:heavy stego --method lfvsn --device cpu \
  pack /data/cover.mp4 /data/secret1.mp4 /data/secret2.mp4 -o /data/stego.mkv
```

При извлечении **обязательно** укажите, сколько роликов спрятано, через `--num-video 2` —
в контейнере это число не сохраняется, угадать его нельзя:

```bash
docker run --rm -v "$PWD:/data" \
  -e LFVSN_WEIGHTS=/weights/lfvsn \
  -v "$PWD/stego/engines/lfvsn/weights:/weights/lfvsn:ro" \
  stego:heavy stego --method lfvsn --device cpu --num-video 2 \
  extract /data/stego.mkv -o /data/recovered
```

Результат: `recovered/recovered_secrets.zip` (оба ролика одним архивом) плюс
`recovered_secret_1.mp4` и `recovered_secret_2.mp4` по отдельности.
В UI: при упаковке выберите несколько файлов в окне загрузки секретов; при извлечении
укажите «Число скрытых роликов». Три и больше роликов — по тому же принципу
(веса `lfvsn_3video.pth` и т.д., `--num-video 3` и т.д., максимум 7).

### SteganoGAN: файл в изображение

Положите `cover.png` и небольшой `secret.txt` в текущую папку:

```bash
docker run --rm -v "$PWD:/data" \
  -e STEGANOGAN_WEIGHTS=/weights/steganogan \
  -v "$PWD/stego/engines/steganogan/weights:/weights/steganogan:ro" \
  stego:heavy stego --method steganogan --device cpu --architecture dense \
  pack /data/cover.png /data/secret.txt -o /data/stego.png

docker run --rm -v "$PWD:/data" \
  -e STEGANOGAN_WEIGHTS=/weights/steganogan \
  -v "$PWD/stego/engines/steganogan/weights:/weights/steganogan:ro" \
  stego:heavy stego --method steganogan --device cpu --architecture dense \
  extract /data/stego.png -o /data/recovered
```

Для начала используйте изображение от 512×512 и короткий текст. Для базовой архитектуры
замените `dense` на `basic` в обеих командах и подключите `basic.steg`.

Примеры CLI выше используют CPU. Для NVIDIA GPU добавьте `--gpus all` в параметры
`docker run` перед именем тяжёлого образа и замените `--device cpu` на `--device cuda`.
В UI устройство выбирается автоматически.

Сохраняйте файлы с секретом без перекодирования: оно может повредить или удалить скрытые данные.
