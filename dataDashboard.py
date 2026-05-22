import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from sklearn.datasets import load_iris


st.set_page_config(page_title="Iris Dashboard", layout="wide")

@st.cache_data
def load_data():
    iris = load_iris()
    df = pd.DataFrame(iris.data, columns=["sepal_length", "sepal_width", "petal_length", "petal_width"])
    df["species"] = pd.Categorical.from_codes(iris.target,iris.target_names)
    return df


df = load_data()


num_cols = ["sepal_length", "sepal_width", "petal_length", "petal_width"]
species_colors = {"setosa": "#e74c3c", "versicolor": "#3498db", "virginica": "#2ecc71"}


with st.sidebar:
    st.header("Filters")
    selected_species = st.multiselect(
        "Species",
        options=df["species"].unique().tolist(),
        default=df["species"].unique().tolist(),
    )

    sl_min, sl_max = float(df["sepal_length"].min()), float(df["sepal_length"].max())
    sepal_range = st.slider("Sepal Length Range", sl_min, sl_max, (sl_min, sl_max))
    pl_min, pl_max = float(df["petal_length"].min()), float(df["petal_length"].max())
    petal_range = st.slider("Petal Length Range", pl_min, pl_max, (pl_min, pl_max))
 
    st.header("Chart Options")
 
    x_axis = st.selectbox("Scatter X Axis", num_cols, index=0)
    y_axis = st.selectbox("Scatter Y Axis", num_cols, index=2)

    hist_col = st.selectbox("Histogram / Box Feature", num_cols, index=0)
    bin_count = st.slider("Histogram Bins", 10, 60, 25)

filtered = df[
    df["species"].isin(selected_species) &
    df["sepal_length"].between(*sepal_range) &
    df["petal_length"].between(*petal_range)
]


m1, m2, m3, m4 = st.columns(4)
m1.metric("Records", len(filtered))
m2.metric("Avg Sepal Length", f"{filtered['sepal_length'].mean():.2f}")
m3.metric("Avg Petal Length", f"{filtered['petal_length'].mean():.2f}")
m4.metric("Species", len(filtered["species"].unique()))

st.divider()

col1, col2 = st.columns(2)


with col1:
    st.subheader("Scatter Plot")
    fig = px.scatter(
        filtered, x=x_axis, y=y_axis, color="species",
        color_discrete_map=species_colors,
        labels={x_axis: x_axis.replace("_", " "), y_axis: y_axis.replace("_", " ")},
        template="plotly_white",
    )
    fig.update_traces(marker=dict(size=7, opacity=0.8))
    st.plotly_chart(fig, use_container_width=True)


with col2:
    st.subheader("Histogram")
    fig = px.histogram(
        filtered, x=hist_col, color="species", nbins=bin_count,
        color_discrete_map=species_colors,
        labels={hist_col: hist_col.replace("_", " ")},
        barmode="overlay", opacity=0.7, template="plotly_white",
    )
    st.plotly_chart(fig, use_container_width=True)

col3, col4 = st.columns(2)

with col3:
    st.subheader("Box Plot")
    fig = px.box(
        filtered, x="species", y=hist_col, color="species",
        color_discrete_map=species_colors,
        labels={"species": "species", hist_col: hist_col.replace("_", " ")},
        template="plotly_white",
    )
    fig.update_traces(boxpoints="all", jitter=0.3, pointpos=-1.5)
    st.plotly_chart(fig, use_container_width=True)
 

with col4:
    st.subheader("Mean Feature Values by Species")
    means = filtered.groupby("species")[num_cols].mean().reset_index()
    means_melted = means.melt(id_vars="species", var_name="feature", value_name="mean")
    means_melted["feature"] = means_melted["feature"].str.replace("_", " ")
    fig = px.line(
        means_melted, x="feature", y="mean", color="species", markers=True,
        color_discrete_map=species_colors,
        labels={"feature": "feature", "mean": "mean value (cm)"},
        template="plotly_white",
    )
    st.plotly_chart(fig, use_container_width=True)


st.divider()
st.subheader("Correlation Heatmap")


corr = filtered[num_cols].corr()

fig = go.Figure(data=go.Heatmap(
    z=corr.values,
    x=[c.replace("_", " ") for c in corr.columns],
    y=[c.replace("_", " ") for c in corr.index],
    colorscale="RdBu", zmid=0,
    text=corr.values.round(2),
    texttemplate="%{text}",
    hoverongaps=False,
))
fig.update_layout(template="plotly_white", height=350)
st.plotly_chart(fig, use_container_width=True)



st.divider()
st.subheader("Dataset Inspection")
 
tab1, tab2, tab3 = st.tabs(["Data", "Statistics", "Missing Values"])
 
with tab1:
    st.dataframe(filtered.reset_index(drop=True), use_container_width=True, height=300)
    st.caption(f"{len(filtered)} of {len(df)} rows")
 
with tab2:
    st.dataframe(filtered[num_cols].describe().T.style.format("{:.3f}"), use_container_width=True)
 
with tab3:
    missing = df.isnull().sum().reset_index()
    missing.columns = ["column", "missing_count"]
    missing["missing_pct"] = (missing["missing_count"] / len(df) * 100).round(2)
    st.dataframe(missing, use_container_width=True)
    if missing["missing_count"].sum() == 0:
        st.success("No missing values found.")
 