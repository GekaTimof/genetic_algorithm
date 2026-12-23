import contextlib
import html
import io
import re

from build_report import NAMES, ROOT, chart, configuration, load_manifest, write_csv
from verify_results import ET, read_csv, verify


def average(values):
    return sum(values) / len(values)


def deviation(values):
    return (sum((value - average(values)) ** 2 for value in values) / (len(values) - 1)) ** .5 if len(values) > 1 else None


def number(value):
    return "—" if value is None else f"{value:.3f}"


def table(headers, records):
    assert all(len(row) == len(headers) for row in records)
    return ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)] + ["| " + " | ".join(map(str, row)) + " |" for row in records]


def render(lines):
    parts = ['<!doctype html><html lang="ru"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Финальный отчёт: CUDA GA, 3 запуска</title>',
             '<style>html{background:white;color-scheme:light}body{font:16px/1.6 sans-serif;color:#222;max-width:1500px;margin:32px auto;padding:0 20px;overflow-wrap:anywhere}h1{font-size:clamp(1.3rem,3vw,2.2rem)}h2{font-size:clamp(1.1rem,2vw,1.6rem)}table{display:block;overflow-x:auto;border-collapse:collapse;width:100%;font-size:14px;margin:20px 0}td,th{border:1px solid #ccc;padding:7px;white-space:nowrap;text-align:right}th{background:#edf2f7}td:first-child,th:first-child{text-align:left}img{width:100%;height:auto}code{background:#eee;padding:2px 4px}</style><body>']
    in_table = False
    for line in lines:
        if line.startswith("|---"):
            continue
        if line.startswith("|"):
            tag = "td" if in_table else "th"
            if not in_table:
                parts.append("<table>")
                in_table = True
            parts.append("<tr>" + "".join(f"<{tag}>{html.escape(cell.strip())}</{tag}>" for cell in line.strip("|").split("|")) + "</tr>")
            continue
        if in_table:
            parts.append("</table>")
            in_table = False
        if line.startswith("!["):
            alt, source = line[2:].split("](", 1)
            parts.append(f'<img src="{html.escape(source[:-1])}" alt="{html.escape(alt)}">')
        elif line.startswith("#"):
            level = len(line) - len(line.lstrip("#"))
            parts.append(f"<h{level}>{html.escape(line[level:].strip())}</h{level}>")
        elif line:
            text = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", html.escape(line))
            parts.append("<p>" + re.sub(r"`([^`]+)`", r"<code>\1</code>", text) + "</p>")
    if in_table:
        parts.append("</table>")
    return "\n".join(parts + ["</body></html>"])


def main():
    original = load_manifest(ROOT / "results/experiments/modified_suite/manifest.json")
    repeats = load_manifest(ROOT / "results/experiments/modified_repeats/manifest.json")
    classic = next(iter(load_manifest(ROOT / "results/experiments/classic_full/manifest.json").values()))
    threads = load_manifest(ROOT / "results/benchmarks/threads_full/manifest.json")
    assert len(original) == 16 and len(repeats) == 32 and len(threads) == 5
    groups = {i: {} for i in range(1, 17)}
    for entry in original.values():
        groups[int(entry["summary"]["experiment"])][1] = entry
    for tag, entry in repeats.items():
        repeat = int(tag.split("_")[1])
        index = int(entry["summary"]["experiment"])
        assert repeat in (2, 3) and repeat not in groups[index]
        groups[index][repeat] = entry
    assert all(set(items) == {1, 2, 3} for items in groups.values())
    output = ROOT / "results/experiments/final_report"
    output.mkdir(parents=True, exist_ok=True)
    plots, tables = output / "plots", output / "tables"
    plots.mkdir(exist_ok=True)
    tables.mkdir(exist_ok=True)
    audit = io.StringIO()
    histories, raw_rows, summaries, parameter_rows = {}, [], [], []
    seeds, fingerprints = set(), set()
    with contextlib.redirect_stdout(audit):
        for index, items in groups.items():
            reference = configuration(ROOT / items[1]["result"])
            for repeat, entry in sorted(items.items()):
                directory = ROOT / entry["result"]
                cfg = configuration(directory)
                assert {k: v for k, v in cfg.items() if k != "seed"} == {k: v for k, v in reference.items() if k != "seed"}
                assert cfg["seed"] not in seeds
                seeds.add(cfg["seed"])
                fingerprint = read_csv(directory / "environment.csv")[0]["starting_population_fingerprint"]
                assert fingerprint not in fingerprints
                fingerprints.add(fingerprint)
                metrics, summary, _ = verify(directory)
                assert summary == entry["summary"] and len(metrics) == 101 and summary["completed"] == "1"
                assert int(cfg["dimensions"]) == 1000 and int(cfg["islands"]) * int(cfg["island_size"]) == 4096
                assert int(cfg["generations"]) == 10000 and cfg["threads"] == "128"
                histories[index, repeat] = metrics
                raw_rows.append(dict(configuration=index, repeat=repeat, result=entry["result"], source_configuration=summary["configuration"],
                                     **{key: value for key, value in summary.items() if key != "configuration"}))
            values = [float(items[r]["summary"]["best_found"]) for r in (1, 2, 3)]
            times = [float(items[r]["summary"]["session_wall_ms"]) / 1000 for r in (1, 2, 3)]
            migrants = int(items[1]["summary"]["migrants_per_island"])
            parameters = dict(version=f"{index:02d} {NAMES[index-1]}", **{k: v for k, v in reference.items() if k != "seed"},
                              actual_migrants=migrants, actual_migration_percent=100*migrants/int(reference["island_size"]))
            parameters.update({f"seed_{r}": items[r]["summary"]["seed"] for r in (1, 2, 3)})
            parameter_rows.append(parameters)
            summaries.append(dict(configuration=index, version=parameters["version"], dimensions=reference["dimensions"], islands=reference["islands"],
                                  island_size=reference["island_size"], generations=reference["generations"], threads=reference["threads"],
                                  dt=int(reference["migration_interval"]), migrants=migrants, migration_percent=parameters["actual_migration_percent"],
                                  Pc=float(reference["crossover_probability"]), Pm=float(reference["mutation_probability"]), A=float(reference["mutation_amplitude"]),
                                  elite=int(reference["elite"]), tournament_win_probability=reference["tournament_win_probability"], runs=3,
                                  f1=values[0], f2=values[1], f3=values[2], mean_best=average(values), sample_sd=deviation(values),
                                  min_best=min(values), max_best=max(values), median_best=sorted(values)[1],
                                  mean_final_best=average([float(items[r]["summary"]["final_best"]) for r in (1,2,3)]),
                                  mean_final_population=average([float(items[r]["summary"]["final_mean"]) for r in (1,2,3)]),
                                  mean_wall_seconds=average(times), sd_wall_seconds=deviation(times), total_wall_seconds=sum(times)))
        for entry in [classic, *threads.values()]:
            verify(ROOT / entry["result"])
        print("PASS 48 modified runs: exactly three per configuration; 48 distinct seeds and initial populations")
        print("PASS repeated configuration snapshots differ only by seed; 32 new runs preserved separately")
        print("PASS classical baseline and five original thread measurements remain available")
    cfg = configuration(ROOT / classic["result"])
    classic_parameters = dict(version="Classic", **{k: v for k, v in cfg.items() if k != "seed"},
                              actual_migrants=int(classic["summary"]["migrants_per_island"]),
                              actual_migration_percent=100*int(classic["summary"]["migrants_per_island"])/int(cfg["island_size"]),
                              seed_1=cfg["seed"], seed_2="", seed_3="")
    write_csv(tables / "all_parameters.csv", [classic_parameters, *parameter_rows])
    for summary in summaries:
        summary["changed_from_base"] = "; ".join(f"{label}={summary[key]:g}" for key, label in
            (("dt", "dt"), ("migrants", "m"), ("Pc", "Pc"), ("Pm", "Pm"), ("A", "A"))
            if summary[key] != summaries[0][key]) or "Base (unchanged)"
    write_csv(tables / "summary_16.csv", summaries)
    write_csv(tables / "all_48_runs.csv", raw_rows)
    combined = [dict(**parameters, **{k:v for k,v in summary.items() if k not in parameters}) for parameters, summary in zip(parameter_rows, summaries)]
    classic_combined = dict.fromkeys(combined[0], "")
    classic_combined.update(classic_parameters)
    cs = classic["summary"]
    classic_combined.update(configuration=0, runs=1, changed_from_base="Different algorithm; Pc=0.9; Pm=0.01; elite=1", dt=int(cfg["migration_interval"]), migrants=classic_parameters["actual_migrants"],
                            migration_percent=classic_parameters["actual_migration_percent"], Pc=float(cfg["crossover_probability"]),
                            Pm=float(cfg["mutation_probability"]), A=float(cfg["mutation_amplitude"]), f1=float(cs["best_found"]),
                            mean_best=float(cs["best_found"]), min_best=float(cs["best_found"]), max_best=float(cs["best_found"]),
                            median_best=float(cs["best_found"]), mean_final_best=float(cs["final_best"]),
                            mean_final_population=float(cs["final_mean"]), mean_wall_seconds=float(cs["session_wall_ms"])/1000,
                            total_wall_seconds=float(cs["session_wall_ms"])/1000)
    write_csv(tables / "parameters_and_results.csv", [classic_combined, *combined])
    mean_histories = {}
    for index in groups:
        reference = histories[index, 1]
        assert all([row["generation"] for row in histories[index, r]] == [row["generation"] for row in reference] for r in (2,3))
        for field in ("best_found", "best", "mean"):
            mean_histories[index, field] = [(int(row["generation"]), average([float(histories[index,r][j][field]) for r in (1,2,3)])) for j,row in enumerate(reference)]
    note = "Mean of three independent runs per configuration; descriptive comparison (n=3)."
    for field in ("best_found", "best", "mean"):
        chart(plots / f"convergence_{field}.svg", [(f"{i:02d} {NAMES[i-1]}", mean_histories[i,field]) for i in groups],
              f"Mean convergence: {field}, three runs", note=note)
    parameter_groups = {"migration_interval":[1,2,3,4,5], "migration_fraction":[1,6,7], "mutation_probability":[1,8,9,10],
                        "mutation_amplitude":[1,11,12,13], "crossover_probability":[1,14,15]}
    for name, indices in parameter_groups.items():
        chart(plots / f"{name}.svg", [(f"{i:02d} {NAMES[i-1]}", mean_histories[i,"best_found"]) for i in indices],
              name.replace("_", " ").title(), "Mean best found f(x)", note=note)
    chart(plots / "three_runs.svg", [(f"Run {r}", [(s["configuration"], s[f"f{r}"]) for s in summaries]) for r in (1,2,3)] +
          [("Mean", [(s["configuration"], s["mean_best"]) for s in summaries])],
          "Final best found: all three runs", "Best found f(x)", "Configuration number", note="Three distinct seeds per configuration. Lines only connect configuration labels.")
    best = min(summaries, key=lambda row: row["mean_best"])
    most_successful = min(raw_rows, key=lambda row: float(row["best_found"]))
    base = summaries[0]
    original_seconds = sum(float(entry["summary"]["session_wall_ms"])/1000 for entry in original.values())
    new_seconds = sum(float(entry["summary"]["session_wall_ms"])/1000 for entry in repeats.values())
    elapsed_new = max(entry["finished"] for entry in repeats.values()) - min(entry["started"] for entry in repeats.values())
    env = read_csv(ROOT / classic["result"] / "environment.csv")[0]
    lines = [
        "# Финальный отчёт: островной генетический алгоритм на CUDA",
        "", "## 1. Объём экспериментов и условия", "",
        "Для каждой из 16 конфигураций модифицированного алгоритма выполнено по **три независимых запуска**: исходный и два дополнительно согласованных. Итого **48 запусков модификации**, из них **32 новых**. Параметры повторов совпадают с исходными; меняется только seed. Все 48 seed и отпечатков начальных популяций различны.",
        "Классическая версия представлена прежним одним полноразмерным запуском: дополнительные повторы классики не заказывались. Пять прежних измерений p сохранены как отдельная серия. Всего с ними — 54 полноразмерных запуска, не считая предварительных benchmark и проверок восстановления.",
        f"Окружение: нативная Windows; GPU **{env['gpu']}**, compute capability {env['compute_major']}.{env['compute_minor']}, CUDA Runtime {env['runtime']}, Driver API {env['driver_api']}. Вычисления выполнялись последовательно на реальной GPU; симуляции нет.",
        "", "## 2. Параметры: что менялось, а что оставалось постоянным", "",
        "Во всех 16 модификациях неизменны: **n=1000, 16 островов по 256 особей (4096 всего), 10000 поколений, диапазон [-100,100], p=128**, вероятность победы лучшего в турнире 0,8; дополнительный элитизм выключен. Все значения изменяемых параметров приведены явно в таблице вместе с результатами — пустые ячейки не означают наследование настроек.",
        "Полная машиночитаемая таблица **всех ключей конфигурации**, включая неизменяемые/технические настройки и seed трёх запусков: `tables/all_parameters.csv`. Параметры и результаты в одном CSV: `tables/parameters_and_results.csv`.",
        "Обозначения: Δt — интервал миграции; m — число мигрантов на остров; m% — фактическая доля; Pc — вероятность скрещивания пары; Pm — вероятность мутации гена; A — амплитуда добавки U(-A,A).",
        "Для №6 согласовано **26 мигрантов = 13 лучших + 13 случайных**, то есть **10,15625%**, а не ровно 10%. Ключ `fraction` является делителем и не используется, когда задан ненулевой `migration_count`; поэтому в таблицах дополнительно показано фактическое число мигрантов.",
        "", "### 2.1. Общие неизменяемые настройки", "",
    ]
    common = ["dimensions", "islands", "island_size", "generations", "threads", "metrics_interval", "checkpoint_interval", "counter_rng", "diagnostics", "verification_interval", "fitness_layout"]
    lines += table(["Ключ", "Классика", "Все 16 модификаций"], [[key, cfg[key], parameter_rows[0][key]] for key in common])
    assert all(all(row[key] == parameter_rows[0][key] for key in common) for row in parameter_rows)
    lines += ["", "### 2.2. Различия операторов", ""]
    lines += table(["Оператор", "Классика", "Все модификации"], [
        ["Отбор", "Лучший из двух разных кандидатов", "Попарное разбиение без повторов; лучший побеждает с P=0,8"],
        ["Сохранение", "Одна элитная особь на остров", "128 победителей неизменны; 128 потомков; элитизма нет"],
        ["Скрещивание", "Двухточечное", "Интервальное; независимый коэффициент для гена каждого потомка"],
        ["Мутация", "Новые неэлитные особи", "Только 128 потомков; выжившие не мутируют"],
        ["Мигранты", "Случайные без повторений", "Половина лучших + половина случайных из остальных"],
        ["Схема обмена", "Центральный буфер; без возврата на исходный остров", "Та же схема"],
    ])
    lines += ["", "Поле tournament_win_probability общего конфигурационного формата у классики не используется: в классическом турнире всегда выбирается лучший. При несрабатывании Pc каждый модифицированный потомок независимо копирует одного случайного родителя целиком, затем мутирует. Внешний архив лучшего решения используется только для отчёта/checkpoint и не возвращается в популяцию.",
              "", "## 3. Главная таблица: параметры каждой версии и результаты", "",
              "f₁/f₂/f₃ — лучшее найденное значение функции за соответствующий запуск. μf — среднее этих трёх значений; s — выборочное стандартное отклонение (делитель n−1). Меньше — лучше. T — среднее полное время запуска, включая инициализацию, проверки и сохранение. Для классики приведён только один результат, разброс не оценивался.", ""]
    headers = ["Версия", "Изменения относительно №1", "Δt", "m", "m%", "Pc", "Pm", "A", "Элита", "f₁", "f₂", "f₃", "μf", "s", "T, с"]
    cs = classic["summary"]
    records = [["Классика (1 запуск)", "Другие операторы; Pc=0,9; Pm=0,01; элита=1", cfg["migration_interval"], classic_parameters["actual_migrants"], f"{classic_parameters['actual_migration_percent']:.8g}",
                float(cfg["crossover_probability"]), float(cfg["mutation_probability"]), float(cfg["mutation_amplitude"]), cfg["elite"], number(float(cs["best_found"])), "—", "—", number(float(cs["best_found"])), "—", number(float(cs["session_wall_ms"])/1000)]]
    for s in summaries:
        records.append([s["version"], s["changed_from_base"].replace("Base (unchanged)", "Нет (база)"), s["dt"], s["migrants"], f"{s['migration_percent']:.8g}", s["Pc"], s["Pm"], s["A"], s["elite"],
                        number(s["f1"]), number(s["f2"]), number(s["f3"]), number(s["mean_best"]), number(s["sample_sd"]), number(s["mean_wall_seconds"])])
    lines += table(headers, records)
    lines += ["", "Широкие таблицы в HTML прокручиваются по горизонтали. n, численность, число поколений и p одинаковы для всех строк и выписаны выше; в полном CSV они также повторены для каждой версии.",
              "", "### 3.1. Финальная популяция и разброс", "",
              "Лучшее за весь запуск не обязательно осталось в последней популяции: модификация неэлитистская. Следующая таблица отдельно показывает минимум/максимум по трём лучшим найденным значениям и среднее качество финальной популяции.", ""]
    lines += table(["Версия", "min f", "max f", "Медиана f", "Среднее финальное лучшее", "Среднее финальное среднее"],
                   [[s["version"], number(s["min_best"]), number(s["max_best"]), number(s["median_best"]), number(s["mean_final_best"]), number(s["mean_final_population"])] for s in summaries])
    lines += ["", "### 3.2. Seed запусков", ""]
    lines += table(["Версия", "Seed 1", "Seed 2", "Seed 3"], [[row["version"], row["seed_1"], row["seed_2"], row["seed_3"]] for row in parameter_rows])
    lines += ["", "## 4. Сравнение и выводы по трём запускам", "",
              f"Лучшая конфигурация **по среднему результату**, а не по одному удачному запуску: **{best['version']}**, μf=**{best['mean_best']:.3f}**, s={best['sample_sd']:.3f}; диапазон [{best['min_best']:.3f}; {best['max_best']:.3f}].",
              f"Лучший отдельный запуск: конфигурация **№{most_successful['configuration']}**, повтор {most_successful['repeat']}, seed={most_successful['seed']}, f=**{float(most_successful['best_found']):.3f}**. Глобальный минимум 0 не достигнут.",
              f"Базовая модификация: μf={base['mean_best']:.3f}, s={base['sample_sd']:.3f}; классический ориентир: f={float(cs['best_found']):.3f} (один запуск). Сравнение с классикой описательное: число повторов различно и настройки операторов различаются.", ""]
    for label, ids in parameter_groups.items():
        selected = min((summaries[i-1] for i in ids), key=lambda s: s["mean_best"])
        lines.append(f"В группе `{label}` наименьшее среднее дала **{selected['version']}**: μf={selected['mean_best']:.3f}, s={selected['sample_sd']:.3f}.")
    lines += ["Три повтора позволяют оценить наблюдаемый разброс, но дают слабую оценку распределения и не доказывают статистическую значимость различий. Seed между конфигурациями не совпадают: парные статистические выводы не делаются. Выбор лучшей из 16 конфигураций по этим же данным также не является независимой проверкой обобщаемости.",
              "", "![Три результата каждой конфигурации](plots/three_runs.svg)",
              "", "## 5. Средние траектории по поколениям", "",
              "Для каждой конфигурации усреднены значения на одинаковых поколениях трёх запусков. Ось функции логарифмическая; график среднего best_found не является траекторией одной особи.",
              "", "![Лучшее найденное](plots/convergence_best_found.svg)", "", "![Лучшее в популяции](plots/convergence_best.svg)", "", "![Среднее в популяции](plots/convergence_mean.svg)"]
    for label in parameter_groups:
        lines += ["", f"![{label}](plots/{label}.svg)"]
    lines += ["", "## 6. Время выполнения", "",
              f"Исходные 16 запусков: **{original_seconds:.3f} с**. Дополнительные 32 запуска: сумма полных времён **{new_seconds:.3f} с**; время от старта первого до завершения последнего по manifest — **{elapsed_new:.3f} с** (включает промежутки между процессами).",
              f"Все 48 запусков модификации: **{original_seconds + new_seconds:.3f} с** по сумме полных времён. Сборка, тесты, пять измерений p, аудит и подготовка отчёта сюда не входят.",
              "Wall time включает CPU-проверки, checkpoint и ввод-вывод; он не равен чистому времени GPU. Частоты, нагрев и фоновая нагрузка могут отличаться между исходной и новой сериями.",
              "", "### 6.1. Отдельная прежняя серия p", "",
              "Эта серия не повторялась и не смешивалась с 48 параметрическими запусками. Одинаковый seed, по одному запуску на p; результат не доказывает универсально оптимальное p.", ""]
    lines += table(["p", "Wall, с", "Фитнес GPU, с", "Отбор GPU, с", "Вариация GPU, с", "Миграция GPU, с"],
                   [[entry["summary"]["threads"]] + [number(float(entry["summary"][key])/1000) for key in ("session_wall_ms", "fitness_gpu_ms", "selection_gpu_ms", "variation_gpu_ms", "migration_gpu_ms")]
                    for entry in sorted(threads.values(), key=lambda entry: int(entry["summary"]["threads"]))])
    lines += ["", "## 7. Корректность, сохранение и воспроизводимость", "",
              "Независимый Python-аудит проверил все 48 модифицированных запусков, классический и пять измерений p: пересчёт Растригина по сохранённым координатам, диапазоны, размеры популяции, глобальные/поостровные метрики, SVG и наличие checkpoint. Для повторов дополнительно проверено полное совпадение параметров, кроме seed. См. `audit.log`.",
              "CUDA-операторы в новой серии не менялись. Ранее CTest прошёл 3/3, включая проверки пяти размеров блока, турниров 80/20, сохранения победителей, миграции и восстановления; Compute Sanitizer memcheck/synccheck не обнаружил ошибок. Полноразмерные классический/модифицированный запуски точно продолжались с поколения 9000, checkpoint первой версии — со 100 до 200. Исходные доказательства и подробности архитектуры сохранены в прежнем `results/experiments/report/REPORT.md`.",
              "Метрики и координаты сохранялись каждые 100 поколений, checkpoint — каждые 1000 и в конце. Полная CPU-сверка популяции — в начале, каждые 1000 поколений и в конце; GPU проверяет конечность/диапазоны при вычислении функции, планы миграции проверяются каждый раз. Входы checkpoint валидируются, есть контрольная сумма случайного повреждения и запись через временный файл.",
              "", "## 8. Состав результатов", "",
              "`tables/parameters_and_results.csv` — все настройки и результаты трёх запусков в одной таблице; `tables/all_parameters.csv` — полные параметры классики и 16 модификаций; `tables/summary_16.csv` — сводная статистика; `tables/all_48_runs.csv` — исходные показатели и пути каждого запуска.",
              "Новые данные и manifest находятся в `results/experiments/modified_repeats/`, исходные — в `results/experiments/modified_suite/`. Завершённые запуски не перезаписывались. Бинарные checkpoint и промежуточные решения сохраняются локально и исключены из Git из-за объёма.",
              "Повторное выполнение `py -3 scripts/experiments.py repeats --directory results/experiments/modified_repeats` пропускает уже завершённые расчёты; `py -3 scripts/final_report.py` заново проверяет файлы и формирует данный отчёт без новых запусков GPU."]
    for name, count in (("all_parameters.csv", 17), ("parameters_and_results.csv", 17), ("summary_16.csv", 16), ("all_48_runs.csv", 48)):
        assert len(read_csv(tables / name)) == count
    for path in plots.glob("*.svg"):
        ET.parse(path)
        curves = re.findall(r'<polyline[^>]* points="([^"]+)"', path.read_text(encoding="utf-8"))
        expected_curves = 16 if path.stem.startswith("convergence_") else 4 if path.stem == "three_runs" else len(parameter_groups[path.stem])
        assert len(curves) == expected_curves
        assert all(len(points.split()) == (16 if path.stem == "three_runs" else 101) for points in curves)
    audit.write("PASS complete parameter/result CSV tables and all aggregate SVG curve/point counts\n")
    (output / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (output / "REPORT.html").write_text(render(lines), encoding="utf-8")
    (output / "audit.log").write_text(audit.getvalue(), encoding="utf-8")
    print(audit.getvalue(), end="")
    print(f"FINAL_REPORT={output.relative_to(ROOT).as_posix()}/REPORT.html")
    print(f"ADDITIONAL_WALL_SECONDS={new_seconds:.6f}")
    print(f"BEST_MEAN_CONFIGURATION={best['configuration']} MEAN={best['mean_best']:.6f} SD={best['sample_sd']:.6f}")


if __name__ == "__main__":
    main()
