"""Build standalone figures and a PDF from the saved CPU diagnostics."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np


BLUE, BROWN, GRAY = "#3276ae", "#ab4f39", "#788692"
LABELS = dict(m3ed="M3ED", winter="FoMo зима", summer="FoMo лето",
              garden="ROVER Garden", park="ROVER Park", rosario="Rosario")


def load_csv(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def roc(score, positive):
    order = np.argsort(-score, kind="stable")
    label = positive[order]
    end = np.r_[np.flatnonzero(np.diff(score[order]) != 0), len(score)-1]
    tp, fp = np.cumsum(label)[end], np.cumsum(~label)[end]
    return np.r_[0, fp/(~positive).sum()], np.r_[0, tp/positive.sum()]


def make(root):
    d = json.loads((root/"final/results.json").read_text())
    stress = json.loads((root/"stress/results.json").read_text())
    r = d["revision_test"]
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.titlesize": 15, "figure.facecolor": "white"})

    def finish(fig, pdf, name, note):
        fig.text(.07, .035, note, fontsize=9, color="#43515c", va="bottom")
        fig.subplots_adjust(left=.1, right=.96, top=.8, bottom=.22, wspace=.35)
        fig.savefig(root/(name+".png"), dpi=160)
        fig.savefig(root/(name+".svg"))
        pdf.savefig(fig); plt.close(fig)

    with PdfPages(root/"track-influence.pdf") as pdf:
        fig, ax = plt.subplots(1, 2, figsize=(12.8, 7.2))
        fig.suptitle("Неуверенные треки чаще противоречат эталонному движению", x=.07, ha="left", fontsize=18)
        x = np.arange(1, 6)
        bins = r["quintiles"]
        ax[0].bar(x, [v["median_epipolar_error_px"] for v in bins], color=BLUE)
        ax[0].set_ylabel("Медианная эпиполярная ошибка, px")
        ax[1].bar(x, [100*v["fraction_above_3px"] for v in bins], color=BROWN)
        ax[1].set_ylabel("Наблюдения с ошибкой > 3 px, %")
        for a in ax:
            a.set_xticks(x); a.set_xlabel("Пятая часть наблюдений: уверенные → неуверенные")
            a.grid(axis="y", alpha=.15); a.set_axisbelow(True)
        finish(fig, pdf, "revision-quintiles",
               f"M3ED, 3,96–28,32 с: {r['rows']:,} наблюдения, {r['unique_points']:,} отдельных треков. Сигнал — разброс пересмотров CoTracker.\n"
               "Ошибка рассчитана по GT-позам и калибровке. Это геометрическая несогласованность, а не полная ошибка координаты точки.")

        rows = load_csv(root/"final/m3ed-revision-error.csv")
        error = np.array([float(v["GT_epipolar_error_px"]) for v in rows])
        fig, a = plt.subplots(figsize=(12.8, 7.2))
        fig.suptitle("Разброс пересмотров содержит информацию об ошибке", x=.07, ha="left", fontsize=18)
        for key, label, color in (("uncertainty_px", "Наша модель разброса", BLUE),
                                  ("track_age_frames", "Только возраст трека", GRAY)):
            score = np.array([float(v[key]) for v in rows])
            fpr, tpr = roc(score, error > 3)
            a.plot(fpr, tpr, label=label, color=color, lw=2)
        a.plot([0, 1], [0, 1], ":", color="black", label="Случайный порядок")
        a.set(xlabel="Доля ошибочно отмеченных хороших наблюдений", ylabel="Доля найденных наблюдений с ошибкой > 3 px")
        a.legend(loc="lower right"); a.grid(alpha=.15)
        a.text(.55, .28, f"AUC = {r['revision_auc_3px']:.3f}\n95% блочный интервал\n{r['bootstrap_auc_95pct'][0]:.3f}–{r['bootstrap_auc_95pct'][1]:.3f}", transform=a.transAxes)
        finish(fig, pdf, "revision-roc",
               "Неопределённость вычислена без GT. Пересэмплированы 14 временных блоков по 2 с, а не отдельные зависимые наблюдения.\n"
               "Одна запись и старый кэш треков. Встроенный confidence в этом кэше отсутствует. Калибровка вероятностей не проверена.")

        fig, axes = plt.subplots(1, 2, figsize=(12.8, 7.2))
        fig.suptitle("FoMo: согласованная группа может тянуть движение к нулю", x=.07, ha="left", fontsize=18)
        for a, row in zip(axes, [r for r in stress["rows"] if r["case"] == "winter" and r["packet"] in (769, 805)]):
            error = row["absolute_step_length_error_m"]
            values = [error["all"], error["weighted"], error["drop25"], row["random25_median_error_m"]]
            a.bar(np.arange(4), np.array(values)*100, color=[GRAY, BLUE, "#80a6c4", BROWN])
            a.set_xticks(np.arange(4), ["Без весов", "Наши веса", "Убрать 25%\nнеуверенных", "Убрать 25%\nслучайно"], rotation=12)
            a.set_ylabel("Ошибка длины шага, см")
            a.set_title(f"Пакет {row['packet']}, GT: {row['GT_motion_m']*100:.1f} см", loc="left")
            a.grid(axis="y", alpha=.15); a.set_axisbelow(True)
        finish(fig, pdf, "fomo-counterfactual",
               "Два заранее известных проблемных перехода, выбраны при прошлой диагностике. Одинаковые треки, глубина и вращение.\n"
               "GT и ручные контуры не входят в веса. Для случайного удаления — 100 повторов. Это локальная проверка, не APE маршрута.")

        fig, a = plt.subplots(figsize=(12.8, 7.2))
        fig.suptitle("Общий выигрыш в локальном тесте не подтвердился", x=.07, ha="left", fontsize=18)
        cases = d["pair_test"]["cases"]
        names = list(cases)
        ratio = [cases[k]["weighted_mean_abs_step_length_error_m"]/cases[k]["all_mean_abs_step_length_error_m"] for k in names]
        a.bar(np.arange(len(names)), ratio, color=BROWN)
        a.axhline(1., color="black", ls=":")
        a.set_xticks(np.arange(len(names)), [LABELS[k]+f"\nn={cases[k]['packets']}" for k in names])
        a.set_ylabel("Средняя ошибка с весами / без весов")
        a.set_ylim(0, max(ratio)*1.15); a.grid(axis="y", alpha=.15); a.set_axisbelow(True)
        finish(fig, pdf, "multidata-local",
               "157 интервалов из 174 кандидатов, шесть записей. Это веса основной группы движения, не дисперсия пересмотров из первых страниц.\n"
               "Вращение фиксировано по PnP, оценивается длина шага. Пропуски и неподдержанные случаи сохранены. Полный TWIG не перепрогонялся.")

        detail = load_csv(root/"final/individual-deletions.csv")
        fig, a = plt.subplots(figsize=(12.8, 7.2))
        fig.suptitle("Влияние на позу можно оценить через геометрию решателя", x=.07, ha="left", fontsize=18)
        for case in names:
            rows = [r for r in detail if r["case"] == case]
            x = np.array([float(r["predicted_pose_sensitivity_m"]) for r in rows])
            y = np.array([float(r["actual_pose_change_m"]) for r in rows])
            a.scatter(x, y, s=22, alpha=.7, label=LABELS[case])
        a.set_xscale("log"); a.set_yscale("log")
        a.set_xlabel("Предсказанная чувствительность переноса, м")
        a.set_ylabel("Изменение переноса после удаления трека, м")
        a.grid(alpha=.15); a.legend(fontsize=9)
        finish(fig, pdf, "individual-influence",
               "172 удаления по одному треку, один фиксированный средний пакет каждой записи. Spearman по записям: 0,887–0,997.\n"
               "Это новая диагностическая процедура, не штатный сигнал весов TWIG. Сильное влияние не означает, что трек ухудшает физическую точность.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    make(parser.parse_args().root)
