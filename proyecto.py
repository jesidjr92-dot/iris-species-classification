import streamlit as st
import pandas as pd
import plotly.express as px
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
st.set_page_config(page_title='Iris Species Classification', layout='wide')
st.title(' Iris Species Classification Dashboard')

# Cargar datos
iris = load_iris()
df = pd.DataFrame(iris.data, columns=iris.feature_names)
df['species'] = [iris.target_names[i] for i in iris.target]

X = df[iris.feature_names]
y = iris.target

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = RandomForestClassifier(random_state=42)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

# Métricas
acc = accuracy_score(y_test, y_pred)
prec = precision_score(y_test, y_pred, average='weighted')
rec = recall_score(y_test, y_pred, average='weighted')
f1 = f1_score(y_test, y_pred, average='weighted')

col1, col2, col3, col4 = st.columns(4)
col1.metric('Accuracy', f'{acc:.2f}')
col2.metric('Precision', f'{prec:.2f}')
col3.metric('Recall', f'{rec:.2f}')
col4.metric('F1 Score', f'{f1:.2f}')

st.subheader('Predicción de nueva flor')
sl = st.number_input('Sepal length', value=5.1)
sw = st.number_input('Sepal width', value=3.5)
pl = st.number_input('Petal length', value=1.4)
pw = st.number_input('Petal width', value=0.2)

if st.button('Predecir'):
    sample = [[sl, sw, pl, pw]]
    pred = model.predict(sample)[0]
    species = iris.target_names[pred]
    st.success(f'Especie predicha: {species}')

    plot_df = df.copy()
    new_row = pd.DataFrame([[sl, sw, pl, species]], columns=[iris.feature_names[0], iris.feature_names[1], iris.feature_names[2], 'species'])
    fig = px.scatter_3d(plot_df, x=iris.feature_names[0], y=iris.feature_names[1], z=iris.feature_names[2], color='species')
    st.plotly_chart(fig, use_container_width=True)

st.subheader('Visualizaciones')
fig2 = px.histogram(df, x=iris.feature_names[2], color='species')
st.plotly_chart(fig2, use_container_width=True)

fig3 = px.scatter_matrix(df, dimensions=iris.feature_names, color='species')
st.plotly_chart(fig3, use_container_width=True)