"""Build lab 5 from the unmodified course template; execution is separate."""

from pathlib import Path
import nbformat as nb

ROOT = Path(__file__).resolve().parents[1]
n = nb.read(ROOT / "materials/Lab5.ipynb", as_version=4)
n.cells[16].source = n.cells[16].source.replace(" ???", "")
code = {}
code[5] = """
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split, GridSearchCV, KFold
from sklearn.ensemble import BaggingRegressor, StackingRegressor
from sklearn.linear_model import LinearRegression, RidgeCV
from sklearn.neighbors import KNeighborsRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_percentage_error
from scipy.optimize import minimize
import sklearn

SEED = 42
JOBS = 8
ROOT = Path.cwd() if (Path.cwd() / "materials").exists() else Path.cwd().parent
print("sklearn:", sklearn.__version__)
"""
code[6] = """
path = ROOT / "lab5/data/used_cars_UK.csv"
raw = pd.read_csv(path)
print("Размер:", raw.shape)
display(raw.head())
display(raw.isna().sum().rename("Пропуски").to_frame())
"""
code[8] = """
data = raw.drop(columns=["Unnamed: 0", "Service history", "title"]).copy()
engine = data["Engine"].astype("string")
engine_volume = engine.str.extract(r"^(\\d+(?:\\.\\d+)?)L$", expand=False)
data["Engine"] = pd.to_numeric(engine_volume)
unparsed_engine = engine[engine.notna() & data["Engine"].isna()]
print("Engine без распознанного объема:", sorted(unparsed_engine.unique()))

X = data.drop(columns="Price")
y = data["Price"].astype(float)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=SEED
)
train_indices = X_train.index.copy()
test_indices = X_test.index.copy()
X_train = X_train.reset_index(drop=True)
X_test = X_test.reset_index(drop=True)
y_train = y_train.reset_index(drop=True)
y_test = y_test.reset_index(drop=True)

cat_cols = X_train.select_dtypes(include=["object", "string"]).columns.tolist()
num_cols = [c for c in X_train.columns if c not in cat_cols + ["Previous Owners"]]


class RareCategories(TransformerMixin, BaseEstimator):
    def __init__(self, min_fraction=0.01):
        self.min_fraction = min_fraction

    def fit(self, X, y=None):
        frame = pd.DataFrame(X)
        self.frequent_categories_ = []
        for column in frame:
            frequencies = frame[column].value_counts(normalize=True)
            frequent = frequencies[frequencies >= self.min_fraction].index
            self.frequent_categories_.append(set(frequent))
        return self

    def transform(self, X):
        frame = pd.DataFrame(X).copy()
        for column, frequent in zip(frame, self.frequent_categories_):
            frame[column] = frame[column].where(frame[column].isin(frequent), "Other")
        return frame.to_numpy(dtype=object)


def preprocessing(scale=False):
    numeric = Pipeline(
        [
            ("impute", SimpleImputer(strategy="mean")),
            ("scale", StandardScaler() if scale else "passthrough"),
        ]
    )
    owners = Pipeline(
        [
            ("impute", SimpleImputer(strategy="constant", fill_value=0)),
            ("scale", StandardScaler() if scale else "passthrough"),
        ]
    )
    categorical = Pipeline(
        [
            ("impute", SimpleImputer(strategy="constant", fill_value="Other")),
            ("rare", RareCategories()),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        [
            ("numeric", numeric, num_cols),
            ("owners", owners, ["Previous Owners"]),
            ("categorical", categorical, cat_cols),
        ]
    )


def model_pipeline(model, scale=False):
    return Pipeline([("prep", preprocessing(scale)), ("model", model)])


prepared_train = preprocessing().fit_transform(X_train)
print("Train/test:", len(X_train), len(X_test))
print("Признаков после OHE:", prepared_train.shape[1])

rare_counts = {}
for column in cat_cols:
    frequencies = X_train[column].value_counts(normalize=True)
    rare_counts[column] = (frequencies < 0.01).sum()
display(pd.Series(rare_counts, name="Редких категорий").to_frame())

duplicates = raw.drop(columns="Unnamed: 0").duplicated().sum()
row_hashes = pd.util.hash_pandas_object(raw.drop(columns="Unnamed: 0"), index=False)
overlap = row_hashes.loc[test_indices].isin(row_hashes.loc[train_indices]).sum()
print("Повторов в CSV:", duplicates)
print("Тестовых строк с копией в train:", overlap)

cv = KFold(n_splits=5, shuffle=True, random_state=SEED)
results = {}
predictions = {}


def regression_metrics(y_true, y_pred):
    return {
        "RMSE, GBP": np.sqrt(mean_squared_error(y_true, y_pred)),
        "MAPE, %": mean_absolute_percentage_error(y_true, y_pred) * 100,
    }


def evaluate(name, model):
    predictions[name] = model.predict(X_test)
    results[name] = regression_metrics(y_test, predictions[name])
    display(pd.DataFrame(results).T.loc[[name]].round(3))
"""
code[11] = """
bag_default = model_pipeline(BaggingRegressor(random_state=SEED))
bag_default.fit(X_train, y_train)
evaluate("Бэггинг по умолчанию", bag_default)
"""
code[13] = """
bag_grid = {
    "model__n_estimators": [10, 25, 50, 100, 200],
    "model__max_features": [0.2, 0.5, 0.7, 1.0],
    "model__max_samples": [0.5, 0.75, 1.0],
    "model__estimator__max_depth": [4, 6, 8, 10, 20, None],
}
bag_search = GridSearchCV(
    model_pipeline(
        BaggingRegressor(estimator=DecisionTreeRegressor(), random_state=SEED)
    ),
    bag_grid,
    scoring="neg_mean_squared_error",
    cv=cv,
    n_jobs=JOBS,
    pre_dispatch=JOBS,
    error_score="raise",
    verbose=1,
)
bag_search.fit(X_train, y_train)
print("Лучшая конфигурация:", bag_search.best_params_)
print("CV RMSE:", np.sqrt(-bag_search.best_score_))
bag_cv = pd.DataFrame(bag_search.cv_results_)
display(
    bag_cv[["params", "mean_test_score", "std_test_score", "rank_test_score"]]
    .sort_values("rank_test_score")
    .head(10)
)
"""
code[15] = """
bag_best = bag_search.best_estimator_
evaluate("Бэггинг после CV", bag_best)
base_rmse = results["Бэггинг по умолчанию"]["RMSE, GBP"]
new_rmse = results["Бэггинг после CV"]["RMSE, GBP"]
print(
    f"Изменение RMSE: {new_rmse - base_rmse:+.2f} GBP "
    f"({(new_rmse / base_rmse - 1) * 100:+.2f}%)"
)
"""
code[19] = """
def base_models():
    return [
        ("linear", model_pipeline(LinearRegression(), scale=True)),
        ("knn", model_pipeline(KNeighborsRegressor(n_neighbors=5), scale=True)),
        ("tree", model_pipeline(DecisionTreeRegressor(random_state=SEED))),
    ]


single_models = {}
for name, model in base_models():
    model.fit(X_train, y_train)
    single_models[name] = model
    evaluate(name, model)
"""
code[21] = """
base_ids, meta_ids = train_test_split(
    np.arange(len(X_train)), test_size=0.2, random_state=SEED
)
X_base_train = X_train.iloc[base_ids].reset_index(drop=True)
y_base_train = y_train.iloc[base_ids].reset_index(drop=True)
X_meta_train = X_train.iloc[meta_ids].reset_index(drop=True)
y_meta_train = y_train.iloc[meta_ids].reset_index(drop=True)
print("Base/meta/test:", len(base_ids), len(meta_ids), len(X_test))
"""
code[23] = """
blend_models = base_models()
meta_predictions = {}
test_predictions = {}
for name, model in blend_models:
    model.fit(X_base_train, y_base_train)
    meta_predictions[name] = model.predict(X_meta_train)
    test_predictions[name] = model.predict(X_test)
X_meta_train = pd.DataFrame(meta_predictions)
X_meta_test = pd.DataFrame(test_predictions)

target_scale = max(float(y_meta_train.std(ddof=0)), 1.0)
meta_scaled = X_meta_train.to_numpy() / target_scale
target_scaled = y_meta_train.to_numpy() / target_scale


def blending_loss(weights):
    residuals = meta_scaled @ weights - target_scaled
    return np.mean(residuals**2)


def blending_gradient(weights):
    residuals = meta_scaled @ weights - target_scaled
    return 2 * meta_scaled.T @ residuals / len(target_scaled)


model_count = X_meta_train.shape[1]
initial_weights = np.full(model_count, 1 / model_count)
weight_constraint = {
    "type": "eq",
    "fun": lambda weights: weights.sum() - 1,
    "jac": lambda weights: np.ones_like(weights),
}
optimization = minimize(
    blending_loss,
    initial_weights,
    jac=blending_gradient,
    method="SLSQP",
    bounds=[(0, 1)] * model_count,
    constraints=[weight_constraint],
    options={"ftol": 1e-12, "maxiter": 1000},
)
if not optimization.success:
    raise RuntimeError(optimization.message)

blend_weights = optimization.x
display(pd.Series(blend_weights, index=X_meta_train.columns, name="Вес"))
blend_pred = X_meta_test.to_numpy() @ blend_weights
predictions["Блендинг"] = blend_pred
results["Блендинг"] = regression_metrics(y_test, blend_pred)
"""
code[25] = """
display(pd.DataFrame(results).T.round(3))
"""
code[28] = """
stack = StackingRegressor(
    estimators=base_models(), final_estimator=LinearRegression(), cv=cv, n_jobs=JOBS
)
stack.fit(X_train, y_train)
print("Коэффициенты мета-модели:", stack.final_estimator_.coef_)
print("Свободный член:", stack.final_estimator_.intercept_)
"""
code[30] = """
evaluate("Стекинг", stack)
display(pd.DataFrame(results).T.round(3))
"""
code[33] = """
stack_bag = StackingRegressor(
    estimators=base_models() + [("bag", clone(bag_best))],
    final_estimator=LinearRegression(),
    cv=cv,
    n_jobs=JOBS,
)
stack_bag.fit(X_train, y_train)
evaluate("Стекинг с бэггингом", stack_bag)
"""
code[35] = """
tree_grid = {
    "model__max_depth": [4, 6, 8, 10, 20, None],
    "model__min_samples_split": [2, 5, 10],
    "model__max_features": [0.5, 0.7, 1.0],
}
tree_search = GridSearchCV(
    single_models["tree"],
    tree_grid,
    scoring="neg_mean_squared_error",
    cv=cv,
    n_jobs=JOBS,
    pre_dispatch=JOBS,
    error_score="raise",
)
tree_search.fit(X_train, y_train)
print("Параметры дерева:", tree_search.best_params_)
print("CV RMSE дерева:", np.sqrt(-tree_search.best_score_))
evaluate("Дерево после CV", tree_search.best_estimator_)
tuned_bases = base_models()
tuned_bases[2] = ("tree", clone(tree_search.best_estimator_))
stack_tuned = StackingRegressor(
    estimators=tuned_bases + [("bag", clone(bag_best))],
    final_estimator=LinearRegression(),
    cv=cv,
    n_jobs=JOBS,
)
stack_tuned.fit(X_train, y_train)
evaluate("Стекинг с настроенным деревом", stack_tuned)
display(pd.DataFrame(results).T.round(3))
"""
code[38] = """
ridge_meta = Pipeline(
    [
        ("scale", StandardScaler()),
        ("ridge", RidgeCV(alphas=np.logspace(-3, 5, 17))),
    ]
)
stack_ridge = StackingRegressor(
    estimators=tuned_bases + [("bag", clone(bag_best))],
    final_estimator=ridge_meta,
    cv=cv,
    n_jobs=JOBS,
)
stack_ridge.fit(X_train, y_train)
evaluate("Стекинг с Ridge", stack_ridge)
print("alpha:", stack_ridge.final_estimator_.named_steps["ridge"].alpha_)
comparison = pd.DataFrame(results).T
display(comparison.round(3))
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
comparison.plot.barh(y="RMSE, GBP", ax=axes[0], legend=False, color="steelblue")
comparison.plot.barh(y="MAPE, %", ax=axes[1], legend=False, color="darkorange")
axes[0].set(xlabel="RMSE, GBP", title="Ошибка в цене")
axes[1].set(xlabel="MAPE, %", title="Относительная ошибка")
plt.tight_layout()
plt.show()

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
ridge_pred = predictions["Стекинг с Ridge"]
residuals = ridge_pred - y_test
axes[0].scatter(y_test, ridge_pred, alpha=0.35, s=12)
limits = [0, max(y_test.max(), ridge_pred.max())]
axes[0].plot(limits, limits, "--", color="black")
axes[0].set(xlabel="Цена, GBP", ylabel="Прогноз, GBP", title="Стекинг с Ridge")
axes[1].scatter(y_test, residuals, alpha=0.35, s=12)
axes[1].axhline(0, color="black", linestyle="--")
axes[1].set(xlabel="Цена, GBP", ylabel="Ошибка, GBP", title="Остатки")
plt.tight_layout()
plt.show()
"""
metrics_start = code[8].index("cv = KFold")
code[11] = code[8][metrics_start:] + "\n" + code[11]
code[8] = code[8][:metrics_start]

section_breaks = {
    8: [
        ("", ""),
        ("### Редкие категории", "class RareCategories"),
        ("### Предобработка внутри модели", "def preprocessing"),
        ("### Что получилось после подготовки", "prepared_train ="),
    ],
    23: [
        ("### Прогнозы базовых моделей", ""),
        ("### Ошибка линейной мета-модели", "target_scale ="),
        ("### Подбор весов", "model_count ="),
    ],
    35: [
        ("", ""),
        ("### Стекинг с настроенным деревом", "tuned_bases ="),
    ],
    38: [
        ("", ""),
        ("### Сравнение моделей", "comparison ="),
        ("### Прогнозы и остатки", "fig, axes = plt.subplots(1, 2, figsize=(11, 4))"),
    ],
}
sections = {}
for index, breaks in section_breaks.items():
    source = code[index]
    starts = [source.index(marker) if marker else 0 for _, marker in breaks]
    ends = starts[1:] + [len(source)]
    sections[index] = [
        (heading, source[start:end].strip())
        for (heading, _), start, end in zip(breaks, starts, ends)
    ]

for i, src in code.items():
    n.cells[i].source = src.strip()
    n.cells[i].outputs = []
    n.cells[i].execution_count = None

notes = {
    8: "Разделили данные до вычисления средних и частот категорий. Редкими считаем значения с долей меньше 1% в обучающей выборке; неизвестные значения тоже попадают в Other. Engine перевели из литров в число, а Fuel type и Body type оставили категориями. Все преобразования обучаются заново внутри каждого фолда. Для линейной модели и kNN дополнительно масштабируем числовые признаки.",
    16: "Бэггинг усредняет прогнозы деревьев, обученных на бутстрэп-выборках. Это снижает разброс по сравнению с одним глубоким деревом. Сетка содержит все 360 сочетаний из задания, каждое оцениваем на пяти фолдах. Подбираем по MSE, тест в поиске не участвует. RMSE измеряется в фунтах, MAPE показываем в процентах. Эти метрики могут выбирать разные модели: MAPE сильнее учитывает ошибки на дешевых машинах.",
    25: "Для блендинга оставили 20% train под мета-модель. Ее коэффициенты неотрицательны и в сумме равны единице, свободного члена нет: получаем взвешенное среднее трех прогнозов. Это линейная регрессия с ограничениями, которую решаем через SLSQP. Базовые модели после подбора весов не переобучаем на всем train, иначе распределение их прогнозов изменится. У одиночных моделей в сравнении больше обучающих данных: они видели весь train.",
    31: "В стекинге мета-модель учится на out-of-fold прогнозах: для каждой строки базовые модели обучались на других четырех фолдах. После этого базовые модели переобучаются на всем train для прогноза теста. Здесь используем обычную линейную регрессию: коэффициенты могут быть отрицательными, а их сумма не обязана равняться единице. Препроцессор входит в каждую базовую модель, поэтому средние и категории не подсматриваются из ее валидационного фолда.",
    36: "Дерево настраивали по MSE только на train. Затем заменили его в стекинге с бэггингом, сохранив остальные модели. Параметры дерева и бэггинга уже выбраны по всему train; OOF-прогнозы такого стекинга не дают вложенную оценку процедуры подбора. Для сравнения используем отложенный test. Улучшение отдельного дерева не гарантирует улучшения ансамбля: важна еще и разница между ошибками моделей.",
    38: "Ridge добавляет штраф за большие коэффициенты мета-модели. Это полезно, когда прогнозы дерева и бэггинга сильно связаны. Перед Ridge масштабируем мета-признаки, alpha выбирается внутри RidgeCV по обучающим OOF-прогнозам. Все варианты сравниваем на одном тесте. Поскольку смотрим на него несколько раз, результаты подходят для учебного сравнения; для независимой оценки выбранного по этим результатам варианта нужна новая выборка.",
}
out = []
notes[
    8
] += "\n\nВ исходном CSV 826 точных повторов, если не учитывать столбец с индексом. При разбиении 80/20 с random_state=42 у 184 тестовых строк есть точные копии в train. Оставили полную выборку по условию, но такая оценка может занижать ошибку на новых объявлениях. Для практического применения нужно сначала убрать повторы или разделить их группами."
notes[
    16
] += "\n\nПосле подбора получили 200 деревьев с глубиной 20, max_features=0.7 и max_samples=0.75. CV RMSE составил 1468.02 GBP. На тесте улучшения нет: RMSE вырос с 1740.70 до 1768.73 GBP (+1.61%), MAPE с 22.66% до 24.09%. Лучшая конфигурация по CV не обязана быть лучшей на конкретном тесте."
notes[
    25
] += "\n\nПолучились веса 0.184 для линейной модели, 0.491 для kNN и 0.325 для дерева. Блендинг дал RMSE 1894.35 GBP и MAPE 24.92%: RMSE ниже, чем у каждой одиночной модели, но выше, чем у обоих вариантов бэггинга. По MAPE он немного уступил kNN (24.58%)."
notes[
    31
] += "\n\nСтекинг дал RMSE 1844.59 GBP и MAPE 24.72%. Он немного лучше блендинга по обеим метрикам, но уступает бэггингу. После добавления бэггинга RMSE снизился до 1736.19 GBP, MAPE до 22.92%. По RMSE это лучше бэггинга по умолчанию всего на 4.51 GBP, а по MAPE хуже. По одному разбиению такое различие не доказывает превосходство стекинга."
notes[
    36
] += "\n\nДля дерева CV выбрала глубину 8, min_samples_split=5 и max_features=0.7. Его тестовый RMSE снизился с 2031.88 до 1905.37 GBP, MAPE с 29.86% до 27.40%. В стекинге с бэггингом замена дерева снизила RMSE лишь с 1736.19 до 1733.85 GBP, при этом MAPE вырос с 22.92% до 22.95%."
notes[
    38
] += "\n\nRidgeCV выбрала alpha=1. Замена мета-модели не улучшила результат: RMSE 1734.28 GBP против 1733.85 GBP у линейной регрессии, MAPE почти не изменился (22.96% против 22.95%). Минимальный RMSE в этом опыте у стекинга с настроенным деревом, минимальная MAPE у бэггинга по умолчанию (22.66%). При выборе модели нужно заранее определить, какая ошибка важнее."
for i, cell in enumerate(n.cells):
    if i in sections:
        for heading, source in sections[i]:
            if heading:
                out.append(nb.v4.new_markdown_cell(heading))
            out.append(nb.v4.new_code_cell(source))
    else:
        out.append(cell)
    if i in notes:
        out.append(nb.v4.new_markdown_cell(notes[i]))
n.cells = out
n.cells.insert(
    1,
    nb.v4.new_markdown_cell(
        "Данилов Тимофей, Пивоваров Роман.\n\nПредсказываем цену подержанной машины по ее характеристикам. Сравним одиночные модели, бэггинг, блендинг и несколько вариантов стекинга на одном разбиении."
    ),
)
n.metadata.kernelspec = {
    "display_name": "Python 3",
    "language": "python",
    "name": "python3",
}
n.nbformat_minor = 5
for i, cell in enumerate(n.cells):
    cell.id = f"lab5-cell-{i:02d}"
nb.validate(n)
nb.write(n, ROOT / "lab5/Lab5_Danilov_Pivovarov.ipynb")
print("Built", len(n.cells), "cells")
