# Лабораторная работа № 10

## Параллелизация двумерного уравнения теплопроводности

[Отчёт с результатами, графиками и выводами](report.md) · [Анимация решения](report/heat.gif)

| Параметр | Значение |
|---|---|
| Дисциплина | Параллельные вычисления |
| Студент | Юрьев Илья |
| Группа | ПИН-м-о-26-1 |
| Среда измерений | Windows 11 Pro · Python 3.12.4 · Intel MPI 2021.19.2 |

![Изменение поля и его экстремумов во времени](report/heat.gif)

## Структура проекта

| Путь | Содержимое |
|---|---|
| [src/scheme.py](src/scheme.py) | Начальные и граничные условия, шаг явной схемы, последовательная программа |
| [src/parallel.py](src/parallel.py) | Распределение области по полосам и блокам, обмены и сбор результатов |
| [src/check.py](src/check.py) | Проверки трёх версий по независимому расчёту |
| [src/measure.py](src/measure.py) | Измерение времени решения и обменов |
| [src/refine.py](src/refine.py) | Проверка при уменьшении шага по времени |
| [src/animate.py](src/animate.py) | Анимация и отдельные кадры |
| [src/analyze.py](src/analyze.py) | Расчёт показателей, таблицы и графики |
| [report](report) | Сохранённое решение, исходные CSV и рисунки |

## Подготовка

Команды выполняются в PowerShell из корня проекта. Подойдёт окружение предыдущей работы с Numba и Pillow. Для нового окружения Intel MPI желательно использовать путь без кириллицы.

```powershell
$venv = "$env:LOCALAPPDATA\mpi-lab10"
py -3.12 -m venv $venv
& "$venv\Scripts\python.exe" -m pip install -r requirements.txt
$env:Path = "$venv\Scripts;$venv\Library\bin;$env:Path"
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:NUMBA_NUM_THREADS = '1'
$env:I_MPI_FABRICS = 'shm'
$env:I_MPI_PIN = '0'
$env:I_MPI_WAIT_MODE = '1'
```

## Проверка

```powershell
foreach ($p in 1,2,4,8,9,16) {
    mpiexec -n $p python -m mpi4py -m src.check
    if ($LASTEXITCODE) { throw "Ошибка проверки p=$p" }
}
```

## Воспроизведение

Для построения графиков по сохранённым данным достаточно `python -m src.analyze`. Для создания GIF используется `python -m src.animate`. Следующие команды заново выполняют расчёт и заменяют данные в папке report.

```powershell
python -m src.scheme
if ($LASTEXITCODE) { throw "Ошибка последовательного расчёта" }
foreach ($p in 1,2,4,8,9,16) {
    mpiexec -n $p python -m mpi4py -m src.measure
    if ($LASTEXITCODE) { throw "Ошибка измерения p=$p" }
}
python -m src.refine
python -m src.analyze
python -m src.animate
```

[results.npz](report/results.npz) содержит координаты x, y, моменты t и массив u размера 81 × 201 × 201. Элемент `u[k, i, j]` соответствует точке `(x[i], y[j])` в момент `t[k]`. Для визуализации массив слоя транспонируется, чтобы ось x была горизонтальной.

В файлах p*.csv указаны время расчёта и обменов в секундах. Имена serial, line и grid соответствуют последовательному расчёту, полосам и блокам. [Сводные показатели](report/metrics.csv) и [объём обменов](report/traffic.md) пересчитываются автоматически. Текст отчёта относится к исходной серии.
