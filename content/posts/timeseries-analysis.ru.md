---
title: "Анализ временных рядов на Python"
author: "Никита Подложный"
date: "2023-09-02"
format:
    hugo-md:
        output-file: "timeseries-analysis.md"
        html-math-method: katex
        code-fold: true
jupyter: python3
---

<!-- comment it out
<script src="https://cdnjs.cloudflare.com/ajax/libs/require.js/2.3.6/require.min.js" integrity="sha512-c3Nl8+7g4LMSTdrm621y7kf9v3SDPnhxLNhcjFJbKECVnmZHTdo+IRO05sNLTH/D3vA6u1X32ehoLC7WFVdheg==" crossorigin="anonymous"></script>
<script src="https://cdnjs.cloudflare.com/ajax/libs/jquery/3.5.1/jquery.min.js" integrity="sha512-bLT0Qm9VnAYZDflyKcBaQ2gg0hSYNQrJ8RilYldYQ1FxQYoCLtUjuuRuZo+fjqhx/qtq/1itJ0C2ejDxltZVFg==" crossorigin="anonymous"></script>
<script type="application/javascript">define('jquery', [],function() {return window.jQuery;})</script>
<script type="text/javascript">
window.PlotlyConfig = {MathJaxConfig: 'local'};
if (window.MathJax && window.MathJax.Hub && window.MathJax.Hub.Config) {window.MathJax.Hub.Config({SVG: {font: "STIX-Web"}});}
if (typeof require !== 'undefined') {
require.undef("plotly");
requirejs.config({
    paths: {
        'plotly': ['https://cdn.plot.ly/plotly-2.25.2.min']
    }
});
require(['plotly'], function(Plotly) {
    window._Plotly = Plotly;
});
}
</script>
-->



# Введение

Это короткое, но полезное руководство о том, как в пару кликов проанализировать временные ряды с помощью современных библиотек Python.

Стек технологий в этом руководстве:
- `duckdb` и `pandas` для обработки данных
- `prophet` от Facebook для исследования данных и прогнозирования
- `plotly` для визуализации

<details>
<summary>Код</summary>

``` python
import duckdb as db
import pandas as pd
import numpy as np

orders = pd.read_csv('orders_data.csv')
orders.sample()
```

</details>
<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>

|       | Created Date | Country  | City   | Restaurant ID | Restaurant Name       | Order State | Cancel Reason | Cuisine       | Platform | Products in Order | Order Value € (Gross) | Delivery Fee | Delivery Time | Order ID  |
|-------|--------------|----------|--------|---------------|-----------------------|-------------|---------------|---------------|----------|-------------------|-----------------------|--------------|---------------|-----------|
| 44255 | 10.01.2020   | Portugal | Lisbon | 6167          | H3 Armazéns do Chiado | delivered   | NaN           | Mediterranean | ios      | 1                 | €9.55                 | 0.0          | 14.7          | 379143844 |

</div>

## Есть ли в данных заметные закономерности или сезонность?

Любой анализ временных рядов обычно стоит начинать с четырёх ключевых вопросов:

-   Есть ли тренд?
-   Есть ли сезонность, и если да, то какая: аддитивная или мультипликативная?
-   Есть ли явные точки излома (change points), которые нужно учесть?
-   Есть ли выбросы? — Избавьтесь от них!

### Данные

Если вы ещё не пробовали `duckdb`, очень рекомендую: он заметно повышает эффективность, позволяя одновременно пользоваться лучшими возможностями Python и SQL

<details>
<summary>Код</summary>

``` python
df = db.query("""
    SELECT strptime("Created Date", '%d.%m.%Y') as date
        ,"City" as city
        ,count(*) as orders
    FROM
            orders o
    WHERE "Order State" = 'delivered'
    GROUP BY 1, 2
""").to_df()

pivot = df.pivot(index='date', columns='city', values='orders')
pivot.head()
```

</details>
<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>

| city       | Accra | Lisbon |
|------------|-------|--------|
| date       |       |        |
| 2020-01-01 | 124   | 882    |
| 2020-01-02 | 126   | 1104   |
| 2020-01-03 | 76    | 1110   |
| 2020-01-04 | 169   | 784    |
| 2020-01-05 | 198   | 788    |

</div>
<details>
<summary>Код</summary>

``` python
print(f"We have data for {pivot.shape[0]} consecutive days")
```

</details>

    We have data for 59 consecutive days

### Библиотеки

Для исследования и прогнозирования данных я использую собственные обёртки над моделями временных рядов. Они построены на популярных библиотеках от бигтеха, в данном случае — на [Facebook Prophet](https://facebook.github.io/prophet/)

<details>
<summary>Код</summary>

``` python
import datetime
import re

from typing import Optional, List, Tuple

from plotly import express, graph_objects
from plotly.subplots import make_subplots

from prophet import Prophet as FP
from prophet.utilities import regressor_coefficients

from sklearn.preprocessing import MinMaxScaler
```

</details>
<details>
<summary>Код</summary>

``` python
class ModelWrapper:
    """
    Custom Wrapper for popular models for TimeSeries analysis, including but not limited to:
        - Google Causal Impact https://pypi.org/project/causalimpact/
        - Facebook Prophet https://facebook.github.io/prophet/

    Parameters
    ----------
    df: DataFrame containing target variable with `y` name and time frame variable with `date` name
    start_date: the start date of experiment with the format YYYY-MM-DD
    test_days: the number of last days in which the experiment was run
    end_date: the end date of experiment with the format YYYY-MM-DD
    date: timeframe column name
    y: target column name

    Attributes
    ----------
    explore: the chart exploring pre-experiment correlations
    show: visualization of the trained model, please notet that you need to run the model first
    """
    
    def __init__(
        self,
        df: pd.DataFrame,
        start_date: Optional[str] = None,
        test_days: Optional[int] = None,
        end_date: Optional[str] = None,
        date: str = "date",
        y: str = "y"
    ) -> None:

        self.df = df.copy()
        self.date = date
        self.y = y

        if start_date:
            self.start_dt = datetime.datetime.strptime(start_date, "%Y-%m-%d").date()
        elif test_days:
            if pd.core.dtypes.common.is_datetime64_dtype(self.df[self.date].dtype):
                self.start_dt = self.df[self.date].max().date() - datetime.timedelta(days=test_days)
            else:
                self.start_dt = datetime.datetime.strptime(self.df[self.date].max(), "%Y-%m-%d").date() - datetime.timedelta(days=test_days)
        else:
            raise ValueError("You must specify start_date or test_days variable")

        self.end_dt = datetime.datetime.strptime(end_date, "%Y-%m-%d").date() if end_date else None
        self.x = list(self.df.columns.difference([self.date, self.y]).values)
        self._preprocess()

    def _preprocess(self):
        self.df[self.date] = pd.to_datetime(self.df[self.date]).dt.date
        self.df = self.df[[self.y, self.date] + self.x].set_index(self.date).sort_index()
        for column in self.df.columns[self.df.dtypes == "object"]:
            try:
                self.df[column] = self.df[column].astype(float)
            except ValueError:
                raise ValueError("All DataFrame columns except Date must be numeric")

    @staticmethod
    def _save(figure, title: str) -> None:
        figure.write_html(
            re.sub('[-:<>|\/\*\?\"\\\\ ]+', '_',  title.lower()) + ".html"
        )
    
    def explore(
        self,
        scale: bool = True,
        title: str = "pre-experiment correlation",
        x_label: Optional[str] = None,
        y_label: Optional[str] = None,
        width: int = 900,
        height: int = 600,
        save: bool = False,
    ) -> None:
        """
        Plot the dynamic of pre-experiment correlation

        Parameters
        ----------
        scale: whether the samples should be scaled to [0, 1] interval
        title: the title of the chart
        x_label: label for X axis
        y_label: label for Y axis
        width: the width of the chart
        height: the height of the chart
        save: whether you want to save the chart as HTML
        """

        data = self.df.copy()

        if scale:
            scaler = MinMaxScaler(feature_range=(0, 1))
            data[data.columns] = scaler.fit_transform(data)
        
        corr = data[data.index < self.start_dt].corr().iloc[0, 1:]
        
        data = pd.melt(
            data,
            value_vars=list(data.columns),
            var_name="variable",
            value_name="value",
            ignore_index=False,
        )

        chart_title = title + f"""<br><sup>{', '.join(
            [f"{feature}: {round(value, 2)}"
            for feature, value in zip(self.x, corr)]
        )}</sup></br>"""

        figure = express.line(
            data,
            x=data.index,
            y="value",
            color="variable",
            height=height,
            width=width,
            title=chart_title,
        )

        figure.add_vline(x=self.start_dt, line_width=2, line_dash="dash", line_color="white")
        if self.end_dt:
            figure.add_vline(x=self.end_dt, line_width=2, line_dash="dash", line_color="white")
        
        figure.update_traces(hovertemplate="%{y}")
        
        figure.update_xaxes(title_text=x_label if x_label else "Date")
        figure.update_yaxes(title_text=y_label if y_label else "Scaled Axis" if scale else "Original Axis")
        
        figure.update_layout(
            title={
                "x": 0.5,
            },
            legend={
                "x": 0.05,
                "y": 1.05,
                "orientation": "h",
                "title": None
            },
            hovermode="x",
            template="plotly_dark",
            xaxis=dict(hoverformat="%a, %b %d, %Y"),
        )

        if save:
            self._save(figure, title)     
            
        figure.show()

    @staticmethod
    def _add_chart(
        figure,
        data: pd.DataFrame,
        titles: list,
        y: str,
        name: str,
        row: int,
        actual: bool = False,
        y_label: Optional[str] = None,
    ) -> None:
        figure.add_trace(
            graph_objects.Scatter(
                x=data.index,
                y=data[y],
                name=name,
                hovertemplate="%{y}",
                line={"color": "white"},
                legendgroup=f"{row}",
                legendgrouptitle={"text": titles[row]},
                connectgaps=True,
            ),
            row=row,
            col=1,
        )
        figure.add_trace(
            graph_objects.Scatter(
                x=data.index,
                y=data[y + "_upper"],
                name="Upper bound",
                hovertemplate="%{y}",
                line={"color": "deepskyblue", "width": 0.5},
                legendgroup=f"{row}",
                connectgaps=True,
            ),
            row=row,
            col=1,
        )
        figure.add_trace(
            graph_objects.Scatter(
                x=data.index,
                y=data[y + "_lower"],
                name="Lower bound",
                hovertemplate="%{y}",
                fill="tonexty",
                line={"color": "deepskyblue", "width": 0.5},
                legendgroup=f"{row}",
                connectgaps=True,
            ),
            row=row,
            col=1,
        )

        figure.update_yaxes(title_text="" if not y_label else "% Effect" if row == 4 else y_label)

        if actual:
            figure.add_trace(
                graph_objects.Scatter(
                    x=data.index,
                    y=data["response"],
                    name="Actual",
                    hovertemplate="%{y}",
                    line={"color": "red"},
                    legendgroup=f"{row}",
                    connectgaps=True,
                ),
                row=row,
                col=1,
            )
        else:
            figure.add_hline(y=0, line_width=1, line_color="white", row=row, col=1)        

    def show(
        self,
        keep_n_prior_days: Optional[int] = None,
        title: str = "Causal Impact",
        x_label: Optional[str] = None,
        y_label: Optional[str] = None,
        width: int = 900,
        height: int = 600,
        save: bool = False,
    ) -> None:
        """
        Plot the trained model results

        Parameters
        ----------
        keep_n_prior_days: specify the exact number of pre-experiment days you want to keep, skip if you want to show all the time frame
        title: the title of the chart
        x_label: label for X axis
        y_label: label for Y axis
        width: the width of the chart
        height: the height of the chart
        save: whether you want to save the chart as HTML
        """
        try:
            if keep_n_prior_days:
                data = self.result[
                    self.result.index > self.start_dt - datetime.timedelta(days=keep_n_prior_days)
                ]
            else:
                data = self.result.iloc[1:]
        except AttributeError:
            raise AttributeError("To show the results run the model first, use .run() method")
        
        titles = [
            "Model Overview",
            "Actual vs Expected",
            "Effect Size: Actual - Expected",
            "Cumulative Effect",
            "Effect Relative to Expected",
        ]

        if isinstance(self, CausalImpact):
            figure = make_subplots(
                rows=4, cols=1, shared_xaxes=True, subplot_titles=titles[1:]
            )
            for y, name, row in zip(
                ["point_pred", "point_effect", "cum_effect", "rel_effect"],
                ["Expected Values", "Effect Size", "Cumulative Effect", "Relative Effect"],
                range(1, 5)
            ):
                self._add_chart(
                    figure,
                    data,
                    titles,
                    y=y,
                    name=name,
                    row=row,
                    actual=(row == 1),
                    y_label=y_label
                )
        elif isinstance(self, Prophet):
            row = 1
            figure = make_subplots()
            self._add_chart(
                figure,
                data,
                titles,
                y="yhat",
                name="Expected Value",
                row=row,
                actual=True,
                y_label=y_label
            )
        
        figure.update_xaxes(title_text=x_label if x_label else "Date", row=row, col=1)
    
        figure.add_vline(x=self.start_dt, line_width=2, line_dash="dash", line_color="white")
        if self.end_dt:
            figure.add_vline(x=self.end_dt, line_width=2, line_dash="dash", line_color="white")

        figure.update_layout(
            title={
                "x": 0.5,
                "text": title,
            },
            width=width,
            height=height,
            hovermode="x",
            template="plotly_dark",
            legend={
                "x": 0.0,
                "y": -0.2,
                "orientation": "h",
                "groupclick": "toggleitem",
                "traceorder": "grouped",
            },
            xaxis=dict(hoverformat="%a, %b %d, %Y"),
        )
        
        if save:
            self._save(figure, title)
        
        figure.show()
```

</details>
<details>
<summary>Код</summary>

``` python
class CausalImpact(ModelWrapper):

    def run(
        self,
        nseasons: int = 7,
        season_duration: int = 1,
        alpha: float = 0.05,
        **kwargs
    ) -> pd.DataFrame:
        """
        Run causal impact analysis

        Parameters
        ----------
        nseasons: Period of the seasonal components.
            In order to include a seasonal component, set this to a whole number greater than 1.
            For example, if the data represent daily observations, use 7 for a day-of-week component.
            This interface currently only supports up to one seasonal component.
        season_duration: Duration of each season, i.e., number of data points each season spans.
            For example, to add a day-of-week component to data with daily granularity, use model_args = list(nseasons = 7, season_duration = 1).
            To add a day-of-week component to data with hourly granularity, set model_args = list(nseasons = 7, season_duration = 24).
        alpha : Desired tail-area probability for posterior intervals. Defaults to 0.05, which will produce central 95% intervals

        Other Parameters
        ----------------
        **kwargs : model_args variables, available options:
            ndraws: number of MCMC samples to draw.
                More samples lead to more accurate inferences. Defaults to 1000.
            nburn: number of burn in samples.
                This specifies how many of the initial samples will be discarded. defaults to 10% of ndraws.
            standardize_data: whether to standardize all columns of the data before fitting the model.
                This is equivalent to an empirical Bayes approach to setting the priors.
                It ensures that results are invariant to linear transformations of the data.
            prior_level_sd: prior standard deviation of the Gaussian random walk of the local level.
                Expressed in terms of data standard deviations. Defaults to 0.01.
                A typical choice for well-behaved and stable datasets with low residual volatility after regressing out known predictors.
                When in doubt, a safer option is to use 0.1, as validated on synthetic data,
                although this may sometimes give rise to unrealistically wide prediction intervals.
            dynamic_regression: whether to include time-varying regression coefficients.
                In combination with a time-varying local trend or even a time-varying local level,
                this often leads to overspecification, in which case a static regression is safer. Defaults to FALSE.
        """
        
        data = self.df.copy().reset_index()
        prior = [
            data.index.min(),
            int(data[data[self.date] < self.start_dt].index.max())
        ]
        posterior = [
            int(data[data[self.date] >= (self.end_dt if self.end_dt else self.start_dt)].index.min()),
            data.index.max()
        ]
        data.drop(columns=[self.date], inplace=True)
        self.ci = CI(
            data,
            prior,
            posterior,
            model_args={
                "nseasons": nseasons,
                "season_duration": season_duration,
                **kwargs
            },
            alpha=alpha,
        )
        self.ci.run()

    def summary(self, format: str = "summary") -> None:
        """
        Print the summary for Causal Impact Analysis model

        Parameters
        ----------
        format: can be 'summary' to return a table or 'report' to return a natural language description
        """
        try:
            self.ci.summary(format)
        except AttributeError:
            raise AttributeError("To get the summary run the model first, use .run() method")
        self.result = self.ci.inferences.set_index(self.df.index)
        for suffix in ["", "_lower", "_upper"]:
            self.result["rel_effect" + suffix] = self.result["point_effect" + suffix] / self.result["point_pred"]
```

</details>
<details>
<summary>Код</summary>

``` python
class Prophet(ModelWrapper):

    def run(
        self,
        growth: str = "linear",
        weekly_seasonality: bool = True,
        monthly_seasonality: bool = True,
        yearly_seasonality: bool = True,
        seasonality_mode: str = "additive",
        country_holidays: Optional[str] = None,
        outliers: Optional[List[Tuple[str]]] = None,
        floor: Optional[int] = None,
        cap: Optional[int] = None,
        alpha: float = 0.05,
        **kwargs,
    ) -> pd.DataFrame:
        """
        Run time-series forecasting

        Parameters
        ----------
        growth: String 'linear', 'logistic' or 'flat' to specify a linear, logistic or flat trend.
        weekly_seasonality: Fit weekly seasonality.
        monthly_seasonality: Fit monthly seasonality.
        yearly_seasonality: Fit yearly seasonality.
        seasonality_mode: 'additive' (default) or 'multiplicative'.
        country_holidays: country code (e.g. 'RU') of the country whose holiday are to be considered
        outliers: list of time intervals (start date, end date) with the format YYYY-MM-DD where there are outliers
        floor: minimum allowed value for the target variable. It's particularly useful with "logistic" growth type
        cap: maximum allowed value for the target variable. It's particularly useful with "logistic" growth type
        alpha: 1 - width of the uncertainty intervals provided for the forecast.

        Other Parameters
        ----------------
        **kwargs : model_args variables, to reveal the whole list follow the Prophet documentation, for example:
            n_changepoints: Number of potential changepoints to include. Not used
                if input `changepoints` is supplied. If `changepoints` is not supplied,
                then n_changepoints potential changepoints are selected uniformly from
                the first `changepoint_range` proportion of the history.
            changepoint_range: Proportion of history in which trend changepoints will
                be estimated. Defaults to 0.8 for the first 80%. Not used if
                `changepoints` is specified.
            changepoint_prior_scale: Parameter modulating the flexibility of the
                automatic changepoint selection. Large values will allow many
                changepoints, small values will allow few changepoints.
        """

        data = self.df.copy().reset_index().rename(columns={self.date: "ds", self.y: "y"}).sort_values("ds")

        if cap:
            data["cap"] = cap
        if floor:
            data["floor"] = floor

        train, test = data[data["ds"] < self.start_dt], data[data["ds"] >= self.start_dt]

        self.model = FP(
            growth=growth,
            weekly_seasonality=weekly_seasonality,
            yearly_seasonality=yearly_seasonality,
            seasonality_mode=seasonality_mode,
            interval_width=1-alpha,
            **kwargs,
        )
        
        if monthly_seasonality:
            self.model.add_seasonality(name="monthly", period=30.5, fourier_order=5)
            
        if country_holidays:
            self.model.add_country_holidays(country_name=country_holidays)

        if outliers:
            for pair in outliers:
                train.loc[
                    (train["ds"] > datetime.datetime.strptime(pair[0], "%Y-%m-%d").date()) & 
                    (train["ds"] < datetime.datetime.strptime(pair[1], "%Y-%m-%d").date()),
                "y"] = None

        for feature in self.x:
            self.model.add_regressor(feature)

        self.model.fit(train)

        future = self.model.make_future_dataframe(periods=test.shape[0])
        
        self.result = self.model.predict(future.set_index("ds").join(data.set_index("ds")).reset_index())
        self.result["ds"] = self.result["ds"].dt.date
        self.result = self.result.set_index("ds").join(data[["ds", "y"]].set_index("ds")).rename(columns={"y": "response"})

    def summary(
        self,
        width: int = 900,
        height: int = 600,
        save: bool = False,
    ) -> pd.DataFrame:
        """
        Plot the regressors statistics: Coefficients, Impact and Impact Share

        The estimated beta coefficient for each regressor roughly represents the increase
        in prediction value for a unit increase in the regressor value.
        Note that the coefficients returned are always on the scale of the original data
        In addition the credible interval for each coefficient is also returned,
        which can help identify whether each regressor is “statistically significant”.

        On the basis of `seasonality_mode` the model looks like:
            Additive: y(t) ~ trend(t) + seasonality(t) + beta * regressor(t)
            Multiplicative: y(t) ~ trend(t) * ( 1 + seasonality(t) + beta * regressor(t) )

        Therefore, the incremental impact are:
            Additive: increasing the value of the regressor by a unit leads to an increase in y(t) by beta units
            Multiplicative: increasing the value of the regressor by a unit leads to increase in y(t) by beta * trend(t) units

        The Impact is the product of incremental impact(t) * regressor(t) and finally, Share is the percentage of absolute Impact

        Parameters
        ----------
        width: the width of the chart
        height: the height of the chart
        save: whether you want to save the chart as HTML
        """

        try:
            data = regressor_coefficients(self.model)
        except AttributeError:
            raise AttributeError("To get the summary run the model first, use .run() method")
        
        last_day_data, last_day_result = self.df.iloc[-1, :], self.result.iloc[-1, :]

        data["incremental_impact"] = data["coef"] * data["regressor_mode"].apply(lambda x: last_day_result["trend"] if x == "multiplicative" else 1)
        data["impact"] = data.apply(lambda x: x["incremental_impact"] * last_day_data[x["regressor"]], axis=1)
        data["share"] = round(100 * np.abs(data["impact"]) / np.sum(np.abs(data["impact"])), 2)

        def plot_bar(data, y, title):
            figure = express.bar(
                data,
                x="regressor",
                y=y,
                color="regressor",
                color_discrete_sequence=express.colors.sequential.Jet,
            )
            figure.add_hline(y=0, line_width=1, line_color="white")
            figure.update_xaxes(title_text=None)
            figure.update_layout(
                title={
                    "x": 0.5,
                    "text": title,
                },
                width=width,
                height=height,
                hovermode="x",
                template="plotly_dark",
                showlegend=False,
            )

            if save:
                self._save(figure, title)
            
            figure.show()

        for y, title in zip(["coef", "impact"], ["Coefficients", "Impact"]):
            plot_bar(data.sort_values(by="coef", ascending=False), y, title)

        pie = express.pie(
            data.sort_values(by="coef", ascending=False),
            color_discrete_sequence=express.colors.sequential.Jet,
            values="share",
            names="regressor",
            color="regressor",
        )

        pie.update_layout(
            title={
                "x": 0.5,
                "text": "Impact Share",
            },
            width=width,
            height=height,
            hovermode="x",
            template="plotly_dark",
            showlegend=False,
        )

        pie.update_traces(
            marker=dict(
                line=dict(color="black", width=3)
            )
        )

        if save:
            self._save(pie, "Impact Share")

        pie.show()
```

</details>

### Модель

Конечно, можно потратить больше времени, попробовать разные модели вроде скользящих средних и сезонной ARIMA и в итоге выбрать лучшую, но здесь показан короткий путь к довольно хорошей базовой модели — быстрой и достаточно устойчивой.

<details>
<summary>Код</summary>

``` python
model = Prophet(pivot.reset_index(), y="Lisbon", date="date", test_days=7)
model.explore(scale=True, title="Correlation: Lisbon vs Accra", save=True)
```

</details>

{{< plotly obj=correlation_lisbon_vs_accra >}}

Стратегия по умолчанию сохраняет фигуры `plotly` в виде `html`-кода, чтобы их можно было смотреть вне среды iPython.
Но если вам нужен более единообразный способ хранения, вот функция, которая сохраняет `html` как `json`, не собирая фигуру Plotly с нуля.

<details>
<summary>Код</summary>

``` python
import plotly
import json
import re

def plotly_html_to_json(name: str) -> None:
    with open(f"{name}.html", "r", encoding="utf-8") as file:
        html = file.read()
    call_arg_str = re.findall(r"Plotly\.newPlot\((.*)\)", html[-2**16:])[0]
    call_args = json.loads(f'[{call_arg_str}]')
    plotly_json = {'data': call_args[1], 'layout': call_args[2]}    
    figure = plotly.io.from_json(json.dumps(plotly_json))
    figure.write_json(f"{name}.json")
```

</details>

Ключевые выводы:

-   В обоих городах устойчиво растущий тренд
-   Сезонность в городах разная:
    -   аддитивная недельная сезонность в Лиссабоне (четверг, пятница — максимум, воскресенье — минимум)
    -   в Аккре она не так выражена, и паттерн другой (максимум часто приходится на выходные, а пятница — минимум)
-   Точки излома в городах разные:
    -   В Лиссабоне с начала февраля растущий тренд сменился плоским
    -   В Аккре тренд менее заметен, а с учётом разницы в абсолютных числах уверенность в таком тренде гораздо ниже
-   Есть выбросы:
    -   В Лиссабоне 26 февраля — аномально высокое значение, причиной может быть национальный праздник — карнавал 25 февраля
    -   Кроме того, 14 февраля — не государственный праздник, но отличный повод для романтического ужина дома при свечах
    -   В Аккре 7 февраля — аномально низкое значение, это может стать предметом детального анализа (немного разберём его ниже)
    -   Более того, 26 февраля — максимум и для Ганы, возможно, в обоих городах проходила какая-то промоакция
    -   И последняя точка данных должна быть минимумом для Аккры, но в любом случае выглядит слишком низкой — возможно, в датасет попали не все заказы до конца дня

### Разбор выбросов

Чтобы интерпретировать выбросы, можно, например, посмотреть на долю успешных доставок (Delivery Success rate)

<details>
<summary>Код</summary>

``` python
db.query("""
WITH temp AS (
    SELECT "Created Date"
        ,"City"
        ,"Order State"
        ,COUNT("Order ID") as "Orders Count"
    FROM
            orders o
    WHERE "City" in ('Accra', 'Lisbon')
        AND "Created Date" IN (
            '06.02.2020',
            '07.02.2020',
            '08.02.2020',
            '26.02.2020',
            '27.02.2020',
            '28.02.2020'
        )
    GROUP BY ALL
),

totals AS (
    SELECT "Created Date"
        ,"City"
        ,SUM("Orders Count") AS "Orders Total"
    FROM temp
    GROUP BY 1, 2
)
SELECT temp.*, 100 * ROUND("Orders Count"/"Orders Total", 4) AS "Share"
FROM temp
JOIN totals
USING ("Created Date", "City")
ORDER BY ALL
""").to_df()
```

</details>
<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>

|     | Created Date | City   | Order State | Orders Count | Share |
|-----|--------------|--------|-------------|--------------|-------|
| 0   | 06.02.2020   | Accra  | delivered   | 229          | 91.60 |
| 1   | 06.02.2020   | Accra  | failed      | 11           | 4.40  |
| 2   | 06.02.2020   | Accra  | rejected    | 10           | 4.00  |
| 3   | 06.02.2020   | Lisbon | delivered   | 1855         | 98.78 |
| 4   | 06.02.2020   | Lisbon | failed      | 1            | 0.05  |
| 5   | 06.02.2020   | Lisbon | rejected    | 22           | 1.17  |
| 6   | 07.02.2020   | Accra  | delivered   | 161          | 86.10 |
| 7   | 07.02.2020   | Accra  | failed      | 23           | 12.30 |
| 8   | 07.02.2020   | Accra  | rejected    | 3            | 1.60  |
| 9   | 07.02.2020   | Lisbon | delivered   | 1725         | 99.19 |
| 10  | 07.02.2020   | Lisbon | failed      | 4            | 0.23  |
| 11  | 07.02.2020   | Lisbon | rejected    | 10           | 0.58  |
| 12  | 08.02.2020   | Accra  | delivered   | 264          | 95.65 |
| 13  | 08.02.2020   | Accra  | failed      | 4            | 1.45  |
| 14  | 08.02.2020   | Accra  | rejected    | 8            | 2.90  |
| 15  | 08.02.2020   | Lisbon | delivered   | 1246         | 99.12 |
| 16  | 08.02.2020   | Lisbon | failed      | 6            | 0.48  |
| 17  | 08.02.2020   | Lisbon | rejected    | 5            | 0.40  |
| 18  | 26.02.2020   | Accra  | delivered   | 355          | 96.47 |
| 19  | 26.02.2020   | Accra  | failed      | 6            | 1.63  |
| 20  | 26.02.2020   | Accra  | rejected    | 7            | 1.90  |
| 21  | 26.02.2020   | Lisbon | delivered   | 2307         | 98.84 |
| 22  | 26.02.2020   | Lisbon | failed      | 8            | 0.34  |
| 23  | 26.02.2020   | Lisbon | rejected    | 19           | 0.81  |
| 24  | 27.02.2020   | Accra  | delivered   | 300          | 92.31 |
| 25  | 27.02.2020   | Accra  | failed      | 13           | 4.00  |
| 26  | 27.02.2020   | Accra  | rejected    | 12           | 3.69  |
| 27  | 27.02.2020   | Lisbon | delivered   | 2201         | 98.79 |
| 28  | 27.02.2020   | Lisbon | failed      | 6            | 0.27  |
| 29  | 27.02.2020   | Lisbon | rejected    | 21           | 0.94  |
| 30  | 28.02.2020   | Accra  | delivered   | 206          | 85.83 |
| 31  | 28.02.2020   | Accra  | failed      | 17           | 7.08  |
| 32  | 28.02.2020   | Accra  | rejected    | 17           | 7.08  |
| 33  | 28.02.2020   | Lisbon | delivered   | 2030         | 98.88 |
| 34  | 28.02.2020   | Lisbon | failed      | 7            | 0.34  |
| 35  | 28.02.2020   | Lisbon | rejected    | 16           | 0.78  |

</div>

Если вы фанат `pandas`, то, конечно, может быть проще сделать похожие операции в привычном пакете, и это даже может показаться более питоничным. Но поверьте: как только вы начнёте пользоваться `duckdb`, окажется, что некоторые операции, например сложные джойны и оконные функции, просто естественнее для SQL, и в SQL вы сами собой делаете их быстрее. Работайте с умом, а не через силу: если вы изобретаете велосипед, переписывая SQL-подобные преобразования на Pandas, никто, кроме вашего внутреннего перфекциониста, этого не оценит.

#### Альтернатива на Pandas

<details>
<summary>Код</summary>

``` python
temp = orders[
    (
        (orders["City"] == "Accra") | 
        (orders["City"] == "Lisbon")
    ) &
    (
        (orders["Created Date"] == '06.02.2020') |
        (orders["Created Date"] == '07.02.2020') |
        (orders["Created Date"] == '08.02.2020') |
        (orders["Created Date"] == '26.02.2020') |
        (orders["Created Date"] == '27.02.2020') |
        (orders["Created Date"] == '28.02.2020') 
    )
].groupby(["Created Date", "City", "Order State"]).agg({"Order ID": "count"})

temp.join(
    temp.groupby(["Created Date", "City"]).sum(), on=["Created Date", "City"], rsuffix=" Total"
).apply(
    lambda x: 100 * round(x["Order ID"] / x["Order ID Total"], 4), axis=1
)
```

</details>

**Инсайт**: беглый анализ за 7 и 28 февраля показывает, что доля доставленных заказов в Аккре ниже обычного, а в Лиссабоне такого падения нет, — это одна из возможных причин выбросов

## Прогноз числа заказов на следующие 4 недели

Корреляция между городами не настолько высока (коэффициент Пирсона меньше 0.5), чтобы её использовать, взяв вторую страну в качестве предиктора

### Португалия (Лиссабон)

#### Обучение

<details>
<summary>Код</summary>

``` python
model = Prophet(pivot["Lisbon"].reset_index(), y="Lisbon", date="date", test_days=7)
```

</details>

Учитываем всю логику, описанную в предыдущем пункте:
- линейный тренд
- недельная аддитивная сезонность
- Карнавал и День святого Валентина как выбросы

Последняя неделя — валидационный период

<details>
<summary>Код</summary>

``` python
model.run(
    growth='linear',
    yearly_seasonality=False,
    monthly_seasonality=False,
    seasonality_mode='additive',
    country_holidays='PT',
    outliers=[("2020-02-13", "2020-02-15")]
)

model.show(
    title="Lisbon",
    y_label="Orders, #",
    save=True,
)
```

</details>

{{< plotly obj=lisbon >}}

**Итог**: модель хорошо описывает данные, последняя неделя ожидаемо выходит за верхние границы из-за праздника

#### Прогноз

<details>
<summary>Код</summary>

``` python
libon = model.model.make_future_dataframe(periods=36).join(pivot["Lisbon"], on="ds")

model = Prophet(libon, y="Lisbon", date="ds", test_days=28)

model.run(
    growth='linear',
    yearly_seasonality=False,
    monthly_seasonality=False,
    seasonality_mode='additive',
    country_holidays='PT',
    outliers=[("2020-02-13", "2020-02-15")]
)

model.show(
    title="Lisbon Prognosis",
    y_label="Orders, #",
    save=True,
)
```

</details>

{{< plotly obj=lisbon_prognosis >}}

### Гана (Аккра)

Тот же алгоритм для Аккры

#### Обучение

<details>
<summary>Код</summary>

``` python
model = Prophet(pivot["Accra"].reset_index(), y="Accra", date="date", test_days=7)
```

</details>

Учитываем всю логику, описанную в предыдущем пункте:
- линейный тренд
- недельная аддитивная сезонность
- 7 и 28 февраля как выбросы

Последняя неделя — валидационный период

<details>
<summary>Код</summary>

``` python
model.run(
    growth='linear',
    yearly_seasonality=False,
    monthly_seasonality=False,
    seasonality_mode='additive',
    outliers=[("2020-02-06", "2020-02-08"), ("2020-02-27", "2020-02-29")]
)

model.show(
    title="Accra",
    y_label="Orders, #",
    save=True,
)
```

</details>

{{< plotly obj=accra >}}

**Итог**: модель хорошо описывает данные, но последняя неделя выходит за нижние границы доверительного интервала. Как мы разобрали выше, одна из причин — падение доли успешных доставок; в любом случае учтём эту неделю в прогнозе на март.

#### Прогноз

<details>
<summary>Код</summary>

``` python
accra = model.model.make_future_dataframe(periods=36).join(pivot["Accra"], on="ds")

model = Prophet(accra, y="Accra", date="ds", test_days=28)

model.run(
    growth='linear',
    yearly_seasonality=False,
    monthly_seasonality=False,
    seasonality_mode='additive',
    outliers=[("2020-02-06", "2020-02-08"), ("2020-02-27", "2020-02-29")]
)

model.show(
    title="Accra Prognosis",
    y_label="Orders, #",
    save=True,
)
```

</details>

{{< plotly obj=accra_prognosis >}}

Несколько замечаний:

1.  Лиссабон:
    1.  **День святого Валентина**: 14 февраля был необычным днём, и, судя по кухням, характерным для этой даты, моя первоначальная догадка, похоже, верна. Бургеры — основная кухня — в этот день были не так популярны, зато случились всплески у блюд для компаний и «романтической» еды, а именно японской (суши) и итальянской (пицца), а также у завтраков, мороженого и десертов
    2.  **Средний чек**: в топовые дни недели вместе с числом заказов растёт и средний чек — заказывает не только больше людей, но и каждый заказывает больше
2.  Аккра:
    1.  **Доля доставленных заказов**: во-первых, в целом доля доставленных заказов в Аккре ниже, чем в Лиссабоне (статистическую значимость проверяем ниже), во-вторых, если внимательнее посмотреть на динамику, 7 февраля (драйвер: ios failed) и 28 февраля (драйвер: android rejected) действительно были проблемы
    2.  **Время доставки**: у времени доставки растущий тренд; одна из возможных причин — подключение новых поставщиков, но проверить это точно на одном только имеющемся временном отрезке невозможно

### Заключение

**Вместо резюме**: если у вас мало времени, чтобы глубоко погружаться в детали (это не значит, что решать можно только хорошо поставленные задачи, иногда это просто значит, что времени действительно немного), используйте этот высокоуровневый подход, чтобы исследовать данные и сразу получить инсайты об их структуре. Ведь в конце концов на исследование данных можно потратить сколько угодно времени, а бизнес ждать никогда не хочет.
