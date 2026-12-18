"""Render the final Showcase from saved results without fitting or predicting."""

import argparse
import base64
import json
import re
from pathlib import Path
from textwrap import dedent

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd


LABELS = {
    "ridge_fe": "Ridge · выбранный FE",
    "catboost_base": "CatBoost · исходные",
    "catboost_optuna": "CatBoost · Optuna",
    "lightgbm_base": "LightGBM · исходные",
    "lightgbm_optuna": "LightGBM · Optuna",
    "xgboost_base": "XGBoost · исходные",
    "xgboost_optuna": "XGBoost · Optuna",
    "random_forest_base": "Random Forest · исходные",
    "random_forest_optuna": "Random Forest · Optuna",
    "mean": "Среднее четырёх моделей",
    "stacking": "Временной stacking",
}
BASE_LABELS = ["CatBoost", "LightGBM", "XGBoost", "RF · Optuna"]
INK, TEAL, GRID = "#19344d", "#14697e", "#dce6ee"
PALETTE = {"base": TEAL, "optuna": "#778cb5", "fe": "#8493a3", "ensemble": "#a65a25"}


def number(value, places=2):
    return f"{value:,.{places}f}".replace(",", " ").replace(".", ",")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def table(headers, rows, align=None):
    align = align or ["---"] * len(headers)
    return "\n".join("| " + " | ".join(row) + " |" for row in (headers, align, *rows))


def cell(cell_id, source, image_path=None):
    result = {"cell_type": "markdown", "id": cell_id, "metadata": {},
              "source": dedent(source).strip().splitlines(keepends=True)}
    if image_path is not None:
        result["attachments"] = {
            image_path.name: {"image/png": base64.b64encode(image_path.read_bytes()).decode()},
        }
    return result


def add_navigation(cells):
    entries = []
    for item in cells:
        if item["id"] == "project":
            continue
        source = "".join(item["source"])
        source = re.sub(r'^<a id="toc-[^"]+"></a>\n\n|^\[К оглавлению\]\(#table-of-contents-final\)\n\n?', "", source, flags=re.M)
        lines = []
        number_in_cell = 0
        for line in source.splitlines():
            match = re.fullmatch(r"(#{2,4}) (.+)", line)
            if match:
                depth, title = match.groups()
                previous = next((value for value in reversed(lines) if value), "")
                existing = re.fullmatch(r'<a id="([^"]+)"></a>', previous)
                number_in_cell += 1
                anchor = existing[1] if existing else f"toc-{item['id']}-{number_in_cell}"
                if not existing:
                    lines.extend([f'<a id="{anchor}"></a>', ""])
                entries.append("    " * (len(depth) - 2) + f"- [{title}](#{anchor})")
            lines.append(line)
            if match:
                lines.extend(["", "[К оглавлению](#table-of-contents-final)"])
        item["source"] = "\n".join(lines).splitlines(keepends=True)
    entries.append("- [Команда 13](#showcase-team)")
    cells.insert(1, cell("contents", '<a id="table-of-contents-final"></a>\n\n## Table of Contents\n\n' + "\n".join(entries)))


def stacking_scheme(directory):
    fig, ax = plt.subplots(figsize=(11.2, 2.0), layout="constrained")
    ax.set(xlim=(0, 100), ylim=(-0.1, 3.2))
    for y, start, end, label, color in [
        (2.12, 24, 76, "Обучающее окно внешнего фолда", "#e0edf3"),
        (2.12, 80, 99, "Внешняя проверка", "#efd8c6"),
        (0.95, 24, 46, "Fit четырёх моделей", "#e0edf3"),
        (0.95, 50, 76, "OOF → обучаем Ridge", "#c5e0dc"),
        (0.95, 80, 99, "Прогноз stacking", "#efd8c6"),
    ]:
        ax.barh(y, end-start, left=start, height=0.56, color=color)
        ax.text((start+end)/2, y, label, ha="center", va="center", color=INK)
    ax.text(22, 2.12, "Внешний фолд", ha="right", va="center", color=INK)
    ax.text(22, 0.95, "Один внутренний фолд", ha="right", va="center", color=INK)
    for x,y in [(78,2.12),(48,0.95)]:
        ax.text(x,y+0.38,"24",ha="center",fontsize=9,color=INK)
    ax.annotate("Время", xy=(99,0.15), xytext=(24,0.15), arrowprops={"arrowstyle":"->","color":INK}, color=INK)
    ax.axis("off")
    return save(fig, directory, "stacking_scheme.png")


def shade_closures(ax, closed, step):
    edges = closed.astype("int8").diff().fillna(int(closed.iloc[0]))
    starts = list(edges.index[edges.eq(1)])
    ends = list(edges.index[edges.eq(-1)])
    if closed.iloc[-1]:
        ends.append(closed.index[-1] + step)
    for start, end in zip(starts, ends, strict=True):
        ax.axvspan(start, end, color="#d2d5d8", alpha=.85, linewidth=0, zorder=0)


def axis_style(ax, grid_axis):
    ax.set_axisbelow(True)
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.8)
    ax.tick_params(length=0, labelcolor=INK)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#bccbd7")


def save(fig, directory, name):
    path = directory / name
    fig.savefig(path, dpi=180, facecolor="white")
    plt.close(fig)
    return path


def rankings(comparison, directory):
    fig, ax = plt.subplots(figsize=(11.2, 4.65), layout="constrained")
    labels = [LABELS[key] for key in comparison.index]
    colors = [PALETTE[key.rsplit("_", 1)[1] if "_" in key else "ensemble"] for key in comparison.index]
    vals = comparison["validation_rmse"]
    bars = ax.barh(labels, vals, color=colors, height=0.65)
    ax.invert_yaxis()
    ax.set(xlim=(0, 495), xticks=range(0, 451, 50), xlabel="Validation RMSE, аренд за час")
    ax.bar_label(bars, labels=[number(value) for value in vals], padding=5, color=INK)
    axis_style(ax, "x")
    return save(fig, directory, "validation_rmse.png")


def correlation(diagnostics, directory):
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.85), layout="constrained")
    for ax, split, title in zip(axes, ("oof", "validation"), ("OOF на Train", "Validation"), strict=True):
        bases = diagnostics["bases"]
        matrix = pd.DataFrame(diagnostics["residual_correlation"][split]).loc[bases, bases].to_numpy()
        heat = ax.imshow(matrix, vmin=0.85, vmax=1, cmap="Blues")
        ax.set(xticks=range(4), yticks=range(4), xticklabels=BASE_LABELS, yticklabels=BASE_LABELS, title=title)
        ax.tick_params(length=0)
        for i, j in np.ndindex(matrix.shape):
            red, green, blue, _ = heat.cmap(heat.norm(matrix[i, j]))
            lightness = 0.213 * red + 0.715 * green + 0.072 * blue
            ax.text(j, i, number(matrix[i, j], 3), ha="center", va="center",
                    color="white" if lightness < 0.5 else INK)
    fig.colorbar(heat, ax=axes, fraction=0.025, label="Коэффициент Пирсона")
    return save(fig, directory, "residual_correlation.png")


def importance_bars(ax, labels, values, title, xlabel, errors=None):
    bars = ax.barh(labels, values, xerr=errors, color=TEAL, height=0.63,
                   error_kw={"elinewidth": 1.1, "capsize": 2.5, "ecolor": INK})
    ax.invert_yaxis()
    ax.set(title=title, xlabel=xlabel, xlim=(0, max(values) * 1.22))
    for bar, value, error in zip(bars, values, errors if errors is not None else [0] * len(values), strict=True):
        ax.annotate(number(value, 1), (value + error, bar.get_y() + bar.get_height() / 2),
                    xytext=(4, 0), textcoords="offset points", va="center", fontsize=9, color=INK)
    axis_style(ax, "x")


def top_method(study, method, count):
    return sorted(study["permutation"][method], key=lambda row: row["mean"], reverse=True)[:count]


def importance_charts(study, directory):
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 3.8), layout="constrained")
    built = sorted(study["built_in"]["percent"].items(), key=lambda row: row[1], reverse=True)[:8]
    importance_bars(axes[0], [name for name, _ in built], [score for _, score in built],
                    "Встроенная важность", "PredictionValuesChange, %")
    pi = top_method(study, "PI", 8)
    importance_bars(axes[1], [row["name"] for row in pi], [row["mean"] for row in pi],
                    "Перестановка отдельных входов", "Прирост RMSE, аренд за час",
                    [row["std"] for row in pi])
    built_pi = save(fig, directory, "builtin_and_pi.png")

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 3.65), layout="constrained")
    for ax, method, title in zip(
        axes, ("GPI_semantic", "GPI_association"), ("Смысловые группы", "Группы по связям на Train"), strict=True,
    ):
        groups = [row for row in top_method(study, method, 8) if len(row["columns"]) > 1][:5]
        labels = [row["name"] if method == "GPI_semantic" else row["name"] + " · " +
                  (", ".join(row["columns"]) if len(row["columns"]) < 3 else "синус и расстояния до пиков")
                  for row in groups]
        importance_bars(ax, labels, [row["mean"] for row in groups], title,
                        "Прирост RMSE, аренд за час", [row["std"] for row in groups])
    return built_pi, save(fig, directory, "gpi.png")


def test_charts(run, directory):
    predictions = pd.read_csv(run / "test/predictions.csv", parse_dates=["timestamp"]).set_index("timestamp")
    hourly = pd.read_csv(run / "test/hourly.csv")
    pairs = predictions[["actual", "prediction"]]
    fig, axes = plt.subplots(2, 1, figsize=(11.2, 4.35), layout="constrained")
    daily = pairs.resample("1D").mean()
    week = pairs.asfreq("h").iloc[:168]
    for ax, frame, title, interval, step in zip(
        axes, (daily, week), ("Среднее по рабочим часам дня", "Первые семь суток, почасовой ряд"),
        (7, 1), (pd.Timedelta(days=1), pd.Timedelta(hours=1)),
        strict=True,
    ):
        shade_closures(ax, frame["actual"].isna(), step)
        ax.plot(frame.index, frame["actual"], color=INK, label="Факт")
        ax.plot(frame.index, frame["prediction"], color="#bc6525", linestyle="--", label="Прогноз")
        ax.xaxis.set_major_locator(mdates.DayLocator(interval=interval))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%d.%m"))
        ax.set(ylabel="Аренд за час", title=title, ylim=(0, None))
        axis_style(ax, "y")
    handles, _ = axes[0].get_legend_handles_labels()
    axes[0].legend(handles=[*handles, Patch(facecolor="#d2d5d8", label="Прокат закрыт")],
                   loc="upper right", ncol=3, frameon=False)
    timeline = save(fig, directory, "test_timeline.png")

    fig, ax = plt.subplots(figsize=(11.2, 3.4), layout="constrained")
    ax.bar(hourly["hour"], hourly["mae"], width=0.7, color="#a6c3d4", label="MAE")
    ax.plot(hourly["hour"], hourly["mean_residual"], color="#a65a25",
            marker="o", markersize=4, label="Средний остаток, факт − прогноз")
    ax.set(xticks=range(24), xlim=(-0.6, 23.6), ylim=(0, 625),
           xlabel="Час суток", ylabel="Аренд за час")
    ax.legend(loc="upper center", ncol=2, frameon=False)
    axis_style(ax, "y")
    return timeline, save(fig, directory, "test_hourly.png"), hourly


def render(run, notebook_path):
    comparison = pd.read_csv(run / "comparison.csv", index_col="candidate")
    diagnostics = read(run / "development.json")
    study = read(run / "importance.json")
    locked = read(run / "selection.json")
    refit = read(run / "refit.json")
    test = read(run / "test/report.json")
    winner = comparison.index[0]
    if not (winner == diagnostics["winner"] == study["candidate"] == locked["winner"] == test["winner"] == "catboost_base"):
        raise ValueError("These Showcase conclusions describe the frozen CatBoost result")
    if not (test["lock_sha256"] == refit["lock_sha256"] and test["model_sha256"] == refit["model_sha256"]):
        raise ValueError("Test and refit artifacts differ")

    directory = run / "figures"
    directory.mkdir(exist_ok=True)
    ranking = rankings(comparison, directory)
    corr = correlation(diagnostics, directory)
    built_pi, gpi = importance_charts(study, directory)
    timeline, hour_plot, hourly = test_charts(run, directory)
    book = read(notebook_path)
    # Keep the cover and the ten original development overview cells.
    stop = next(i for i, item in enumerate(book["cells"]) if item["id"] == "individual-models")
    book["cells"] = [c for c in book["cells"][:stop] if c["id"] != "contents"]
    cover = "".join(book["cells"][0]["source"])
    cover = re.sub(r"## Материалы для защиты\n.*?(?=## Команда 13)", "", cover, flags=re.S)
    cover = cover.replace('<a id="showcase-team"></a>\n\n', "").replace(
        "## Команда 13\n", '[К оглавлению](#table-of-contents-final)\n\n<a id="showcase-team"></a>\n\n## Команда 13\n',
    ) if '<a id="showcase-team"></a>' not in cover else cover
    book["cells"][0] = cell("project", cover)

    model_rows = []
    for key, row in comparison.iterrows():
        cv, val = number(row["cv_rmse_mean"]), number(row["validation_rmse"])
        if key == comparison["cv_rmse_mean"].idxmin():
            cv = f"**{cv}**"
        if key == winner:
            val = f"**{val}**"
        model_rows.append([
            LABELS[key], str(int(row["inputs"])) + ("†" if key in ("mean", "stacking") else ""),
            *[number(row[f"cv_F{fold}_rmse"]) for fold in range(1, 5)],
            f"{cv} ± {number(row['cv_rmse_std'])}", number(row["train_rmse"]), val,
            number(row["validation_mae"]), number(row["validation_r2"], 3), number(row["train_fit_seconds"], 3),
        ])
    model_table = table(
        ["Модель", "Входы", "F1", "F2", "F3", "F4", "CV RMSE ± SD", "Train RMSE", "Val RMSE", "Val MAE", "Val R²", "Fit, с"],
        model_rows, ["---"] + ["---:"] * 11,
    )
    book["cells"].append(cell("individual-models", f"""
<a id="individual"></a>

## 9. Сравнение финальных моделей

Девять отдельных вариантов и два ансамбля оценены на одинаковых **6 084 рабочих часах Train** и **1 163 рабочих часах Validation**. Во всех строках совпадают индексы, цели и проверочные окна CV по 1 216 строк. Предобработка обучается внутри фолда. Прогнозы ограничены снизу нулём. Метрики девяти отдельных вариантов повторно сверены по сохранённым прогнозам.

{model_table}

F1–F4 показывают RMSE на следующих по времени блоках Train. SD рассчитано по четырём фолдам. † У ансамблей указано число уникальных имён входов базовых моделей. Stacking получает четыре прогноза базы. **Fit** для одного пайплайна включает его предобработку, для среднего — четыре обучения базы, для stacking — также подготовку OOF и обучение Ridge. Время подбора исключено.

Правило выбора зафиксировано заранее: минимальный Validation RMSE. Validation использовалась для разработки и выбора признаков. Средний CV победителей Optuna отражает также отбор гиперпараметров по этим фолдам.
"""))
    val = comparison["validation_rmse"]
    book["cells"].append(cell("individual-validation", f"""
<a id="individual-findings"></a>

### 9.1. Победитель по Validation RMSE

![Validation RMSE девяти отдельных моделей и двух ансамблей](attachment:{ranking.name})

- **CatBoost с исходными параметрами** получил RMSE **{number(val[winner])}**. Среднее уступило ему **{number(val['mean'] - val[winner])}** по RMSE и дало самую низкую MAE (**{number(comparison.loc['mean', 'validation_mae'])}**). Приоритет RMSE отражает повышенную стоимость крупных промахов.
- **Stacking** получил RMSE **{number(val['stacking'])}**. Дополнительная линейная комбинация не дала выигрыша на следующем временном окне.
- В `03` на общих 16 признаках лидировал LightGBM (**247,30**). После FE CatBoost улучшился с **256,39 до 226,70**, а LightGBM с **247,30 до 236,37**. Optuna снизила средний CV RMSE у всех деревьев, но на Validation помогла только Random Forest (**−4,99**).
""", ranking))
    oof_rows = [str(f["oof_rows"]) for f in diagnostics["outer_folds"]]
    coefficients = list(diagnostics["meta_coefficients"].values())
    symbols = ("CB", "LGBM", "XGB", "RF")
    formula = number(diagnostics["meta_intercept"], 3).replace(",", "{,}")
    for symbol, coefficient in zip(symbols, coefficients, strict=True):
        magnitude = number(abs(coefficient), 3).replace(",", "{,}")
        formula += rf" {'+' if coefficient >= 0 else '-'} {magnitude}\,\widehat y_{{\mathrm{{{symbol}}}}}"
    scheme = stacking_scheme(directory)
    book["cells"].append(cell("ensemble-oof", f"""
<a id="ensemble"></a>

### 9.2. Как проверены ансамбли

База обоих ансамблей одинакова: CatBoost, LightGBM и XGBoost с исходными параметрами плюс Random Forest Optuna. Среднее использует вес **1/4** на прогноз. Stacking следует схеме `03`: в каждом внешнем фолде метамодель Ridge обучается на внутренних OOF-прогнозах, полученных из прошлого с зазором 24 рабочие строки. Для оценки снаружи используются сохранённые прогнозы базы из соответствующего внешнего фолда.

Во внутренних OOF внешних фолдов было {" / ".join(oof_rows)} строк. Проверены порядок времени, непересечение fit и check, отсутствие повторов в проверочных окнах и равенство индексов всех прогнозов. Для Validation метамодель получила **{number(diagnostics['oof_rows'], 0)}** общих OOF-строк Train. Начальный блок служил для обучения базы.

![Временная схема внешней проверки, внутреннего OOF и stacking](attachment:{scheme.name})

Строки, пропущенные между окнами, показаны числом 24. Внутреннее разбиение повторяется четырежды. Для внешней проверки базовые модели обучены на всём внешнем обучающем окне.

Формула метамодели Ridge ($\\alpha=1$), обученной на OOF всего Train для прогноза Validation. Итог ограничивается снизу нулём. Коэффициенты округлены до трёх знаков.

$$
\\widehat y_{{\\mathrm{{stack}}}}=\\max\\!\\left(0,\\;{formula}\\right)
$$
""", scheme))
    book["cells"].append(cell("ensemble-errors", f"""
#### Корреляция ошибок и коэффициенты Ridge

![Корреляции остатков базовых моделей на OOF и Validation](attachment:{corr.name})

Ошибки сильно коррелируют: **0,936–0,958** на OOF и **0,894–0,946** на Validation. Все четыре дерева видят одинаковые временные окна, используют близкие наборы погодных и календарных признаков и прогнозируют одни и те же пики. Поэтому у моделей мало независимых ошибок, которые могли бы взаимно компенсироваться. На следующем временном окне среднее получило RMSE **228,75**, stacking **257,67**. Веса, оценённые на более ранних периодах, не дали выигрыша на Validation. Эти наблюдения не устанавливают единственную причину проигрыша.

Коэффициент LightGBM **−0,717** означает, что при фиксированных прогнозах остальных моделей рост его прогноза на одну аренду уменьшает линейный прогноз Ridge примерно на 0,717 аренды до клиппинга. При сильной корреляции прогнозов Ridge может вычитать общий сигнал, который уже присутствует у других моделей. Коэффициент описывает условную поправку в этой комбинации. Сам LightGBM занял третье место в общем рейтинге Validation.
""", corr))
    book["cells"].append(cell("tree-importance", f"""
<a id="importance"></a>

## 10. Что использует выбранный CatBoost

Все три метода объясняют один и тот же CatBoost с **19 входами**, обученный только на Train. Это версия для сравнения на Validation, до финального переобучения. Исходная ошибка для перестановок составляет **{number(study['baseline_rmse'])} RMSE**.

![Встроенная важность CatBoost и изменение RMSE после одиночной перестановки](attachment:{built_pi.name})

| Метод | Что измеряет |
|---|---|
| PredictionValuesChange | Насколько меняется прогноз дерева при переходах по разбиениям данного признака, с учётом весов листьев. Встроенная мера CatBoost нормирована к 100% и не использует ошибки на Validation. |
| Permutation Importance (PI) | Прирост RMSE на Validation после перестановки одного входа, в арендах за час. На графике среднее и SD по {study['repeats']} повторам, seed {study['seed']}. |
| Grouped Permutation Importance (GPI) | Прирост RMSE в тех же единицах при совместной перестановке группы одним порядком строк. Внутренние связи группы сохраняются. В обоих методах вычитается исходная RMSE той же модели. |

Встроенная важность выделяет **температуру (40,6%)**. В PI наибольшая потеря качества связана с **влажностью (+95,09)** и **типом дня (+89,51)**. Это разные величины. При перестановке одного признака остальные входы сохраняют часть связанной информации, а новые сочетания могут выходить за область реальных наблюдений.
""", built_pi))
    book["cells"].append(cell("group-importance", f"""
### 10.1. Связанные признаки и гипотезы EDA

Смысловые группы задаются по происхождению входов: час и его производные, календарь, температура и влажность, количество осадков и их флаги. Статистические группы строятся только на Train. Для двух числовых входов берём модуль корреляции Спирмена, для числа и категории — ранговое корреляционное отношение, для двух категорий — V Крамера. Иерархическая кластеризация использует расстояние «1 минус связь» и complete linkage: при срезе 0,25 каждая пара в одной группе имеет связь не ниже 0,75.

![Grouped Permutation Importance для смысловых групп и групп по связям](attachment:{gpi.name})

| Группа | Интерпретация |
|---|---|
| Час, синус, косинус и три расстояния до пиков | Совместная перестановка даёт **+509,54 RMSE**, час отдельно **+78,93**. Это согласуется с будничными пиками в 08:00 и 18:00. Кластер связей K11 объединяет синус и расстояния до 08:00 и 18:00. |
| Температура, влажность и точка росы | Смысловая группа даёт **+169,56**. На Train температура и точка росы входят в один кластер, связь **0,925**. GPI K2 составляет **+71,63**, PI температуры **+55,68**, точки росы **+24,90**. |
| Календарь и дождь | `day_type` вместе с днём недели даёт **+115,20**, дождь вместе со своим флагом **+99,63**. Календарная группа согласуется с разной формой спроса в будни и выходные. |

Перестановки могут нарушить временные связи и согласованность между группами. SD отражает вариацию повторов на одном Validation. Эти важности не складываются и не измеряют причинный эффект или итог переобучения после удаления входов. Нулевой вклад снега относится к данному окну Validation.
""", gpi))
    cluster_rows = [
        [r["name"], ", ".join(r["columns"]), number(r["mean"]), number(r["std"])]
        for r in study["permutation"]["GPI_association"]
    ]
    cluster_table = table(["Кластер", "Входы", "ΔRMSE, аренд/ч", "SD"], cluster_rows, ["---", "---", "---:", "---:"])
    book["cells"].append(cell("cluster-table", f"""
#### Полный состав статистических кластеров

Кластеры K1–K12 получили номера в порядке первого появления при обходе списка входов CatBoost. Номер служит идентификатором группы. В таблицу входят и группы из одного признака, для которых GPI совпадает с PI при том же порядке перестановок.

{cluster_table}
"""))
    metrics = test["metrics"]
    member = locked["members"][0]
    params = member["effective_model_params"]
    book["cells"].append(cell("final-test", f"""
<a id="test"></a>

## 11. Финальная оценка зафиксированного CatBoost

До открытия Test были сохранены список **{len(member['columns'])} входов** из `C3 без категории сезона`, seed **{member['seed']}**, CPU, клиппинг по нулю и параметры `iterations={params['iterations']}`, `depth={params['depth']}`, `learning_rate={params['learning_rate']}`. Модель переобучена на **{number(locked['development']['rows'], 0)} рабочих часах Train + Validation**. После записи и загрузки прогнозы на всех {number(refit['reload_checked_rows'], 0)} строках Validation совпали точно.

| Период оценки | Рабочих часов | RMSE | MAE | R² |
|---|---:|---:|---:|---:|
| 07.10.2018 06:00 – 30.11.2018 23:00 | {number(test['working_hours']['rows'], 0)} | **{number(metrics['RMSE'])}** | **{number(metrics['MAE'])}** | **{number(metrics['R2'], 3)}** |

![Факт и прогноз на Test, по дням и по часам первой недели](attachment:{timeline.name})

Из 1 314 календарных часов 96 пришлись на закрытый прокат. На дневном графике серым показаны полностью закрытые дни. Если прокат работал часть дня, показано среднее по рабочим часам. На почасовом графике серым отмечены отдельные часы закрытия. В обоих рядах линии прерываются там, где нет рабочих наблюдений. Период уже оценивался в предыдущих версиях проекта, поэтому результат **ретроспективный**. Все графики построены по прогнозам единственного финального прогона.
""", timeline))
    peaks = hourly.set_index("hour")
    book["cells"].append(cell("test-errors", f"""
### 11.1. Когда модель ошибается

![MAE и средний остаток по часам суток на Test](attachment:{hour_plot.name})

| Час | Рабочих наблюдений | MAE | Средний остаток, факт − прогноз |
|---|---:|---:|---:|
| 08:00 | {int(peaks.loc[8, 'rows'])} | **{number(peaks.loc[8, 'mae'])}** | +{number(peaks.loc[8, 'mean_residual'])} |
| 18:00 | {int(peaks.loc[18, 'rows'])} | **{number(peaks.loc[18, 'mae'])}** | +{number(peaks.loc[18, 'mean_residual'])} |

Наибольшие ошибки приходятся на **08:00 и 18:00**. Это те же часы, в которые EDA показал будничные пики спроса. Средний остаток по Test **+{number(test['mean_residual'])}** аренды в час, а средние остатки положительны для всех 24 часов суток. В этом окне модель систематически недооценивала спрос.

Ошибка на позднем осеннем периоде выше, чем на Validation. Различаются временное окно и обучающий состав финальной модели. Данные не позволяют выделить вклад каждого фактора. Для оператора главный проверяемый риск — нехватка резерва в часы пик.
""", hour_plot))

    book["cells"].append(cell("conclusion", f"""
<a id="conclusion"></a>

## 12. Итоговые выводы

### 12.1. Какая модель показала лучший результат?

В рамках проекта были обучены и сравнены несколько алгоритмов машинного обучения для прогнозирования почасового спроса на аренду велосипедов в Сеуле.

Основным критерием выбора стала метрика **RMSE (Root Mean Squared Error)**. Она измеряет ошибку прогноза в арендах за час и сильнее штрафует большие промахи. **Чем ниже RMSE, тем точнее прогноз по этому критерию.**

| Модель | Validation RMSE | Результат |
|---|---:|---|
| **CatBoost · исходные параметры, 19 признаков** | **{number(val[winner])}** | 1 место |
| Равновесное усреднение четырёх моделей | {number(val['mean'])} | 2 место |
| LightGBM · исходные параметры | {number(val['lightgbm_base'])} | 3 место |

Полные результаты приведены в [общей таблице](#individual).

### 12.2. Почему выбран CatBoost?

**CatBoost показал наименьшее значение RMSE — {number(val[winner])} на валидационной выборке.** Он немного опередил равновесное усреднение четырёх моделей. Разница составила около **0,9% по RMSE**.

По выбранному критерию CatBoost занял первое место среди протестированных моделей на Validation и поэтому был выбран для финальной оценки. Преимущество над усреднением небольшое, и само по себе оно не свидетельствует о существенном превосходстве. У усреднения MAE на этом же периоде была немного ниже.
"""))
    book["cells"].append(cell("conclusion-test", f"""
### 12.3. Финальная проверка на тестовых данных

Для финальной оценки CatBoost с исходными параметрами и 19 отобранными входами переобучили на **Train + Validation**. Весь Test пришёлся на осень. Этот период ранее изучали в проекте, поэтому независимая оценка требует новых данных.

**Результаты CatBoost:**

| Метрика | Значение | Интерпретация |
|---|---:|---|
| RMSE | **{number(metrics['RMSE'])}** | Корень из средней квадратичной ошибки, аренд за час |
| MAE | **{number(metrics['MAE'])}** | Средняя абсолютная ошибка, аренд за час |
| R² | **{number(metrics['R2'],3)}** | Около 73,1% вариации спроса на этом периоде |

MAE = {number(metrics['MAE'])} означает, что абсолютное отклонение прогноза от фактического спроса в среднем составляет примерно 217 аренд за час.

R² = {number(metrics['R2'],3)} показывает, что модель объясняет значительную часть вариации почасового спроса на этом периоде. Наиболее крупные ошибки приходятся на часы пик.
"""))
    book["cells"].append(cell("conclusion-business", f"""
### 12.4. Что это означает для бизнеса?

Главная задача проекта — не просто предсказать число арендованных велосипедов, а помочь системе проката лучше планировать доступность велосипедов в зависимости от времени и погодных условий.

Полученный результат потенциально позволяет:

- Прогнозировать ожидаемый почасовой спрос.
- Планировать необходимое количество доступных велосипедов.
- Учитывать различия в спросе в зависимости от времени, дня недели и календарного типа дня.
- Учитывать погодные условия при прогнозировании аренд.
- Использовать прогноз при планировании работы системы проката.

На Test модель в среднем недооценивала спрос на **{number(test['mean_residual'])} аренды в час**. Самые большие абсолютные ошибки наблюдались около **08:00 и 18:00**, и в оба часа прогноз в среднем был ниже факта. Если планировать резерв напрямую по такому прогнозу, велосипедов к пику может оказаться недостаточно.

Важно учитывать, что текущая модель прогнозирует **общий почасовой спрос**. Для планирования по отдельным станциям понадобятся данные об их спросе и остатках. Для практического применения нужны прогнозы погоды, доступные заранее: в эксперименте использовались фактические погодные наблюдения. Экономический эффект и изменение работы системы проката в проекте не измерялись.
"""))
    book["cells"].append(cell("conclusion-summary", f"""
### 12.5. Общий вывод

На общих 16 признаках по Validation RMSE лидировал LightGBM. После отбора признаков и сравнения с ансамблями по тому же критерию выбрали **CatBoost с исходными гиперпараметрами и 19 признаками**. Его Validation RMSE снизилась с 256,39 на общих входах до **{number(val[winner])}**. Календарные поправки и тип дня улучшили LightGBM. Удаление точки росы у Ridge и астрономические признаки устойчивого выигрыша не дали. Optuna улучшила Validation только у Random Forest, а stacking уступил равновесному среднему.

Итоговые показатели — **RMSE {number(metrics['RMSE'])}, MAE {number(metrics['MAE'])} и R² {number(metrics['R2'],3)}** — характеризуют точность на историческом Test. Недооценка пиков ограничивает применение прогноза для определения резерва без дополнительной проверки на новом периоде.

Таким образом, проект демонстрирует возможность применения методов машинного обучения для прогнозирования спроса и поддержки операционного планирования городской системы велопроката.

#### Воспроизводимость

В `runs/showcase_individual/` сохранены отдельные модели и их прогнозы. В `runs/showcase_final/` доступны общая таблица, вложенные OOF, метамодель, диагностика важности, `selection.json`, сериализованный победитель и единый отчёт Test. Сценарий `src.pipeline.showcase_final` разделяет разработку и явную оценку замороженного артефакта. `src.pipeline.showcase_report` собирает демонстрационный ноутбук и графики из сохранённых данных.
"""))
    add_navigation(book["cells"])
    notebook_path.write_text(json.dumps(book, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=Path("runs/showcase_final"))
    parser.add_argument("--notebook", type=Path, default=Path("notebooks/06_showcase.ipynb"))
    args = parser.parse_args()
    render(args.run, args.notebook)


if __name__ == "__main__":
    main()
