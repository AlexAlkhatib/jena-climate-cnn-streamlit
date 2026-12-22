
# ============================================================
# 🌦️ JENA CLIMATE - APPLICATION STREAMLIT
# Prévision de la température avec Deep Learning
# Chargement automatique depuis GitHub
# ============================================================

import os
import tempfile
import warnings

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf

from sklearn.metrics import mean_absolute_error

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Input,
    Dense,
    Flatten,
    Conv1D,
    Dropout,
    MaxPooling1D,
    SimpleRNN,
    LSTM,
    GRU
)
from tensorflow.keras.callbacks import EarlyStopping

warnings.filterwarnings("ignore")


# ============================================================
# 1. CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Jena Climate",
    page_icon="🌦️",
    layout="wide"
)

st.title("🌦️ Jena Climate")

st.markdown("""
### Prévision météorologique avec le Deep Learning

Cette application analyse les données météorologiques
de Jena et compare plusieurs architectures de réseaux
de neurones pour prévoir la température.
""")

# URL GitHub Raw
DATA_URL = (
    "https://raw.githubusercontent.com/"
    "AlexAlkhatib/jena-climate-cnn/"
    "main/data/jena_climate_2009_2016.csv"
)

TARGET = "T (degC)"

# Variables supprimées, conformément au projet initial
COLS_DROP = [
    "Tpot (K)",
    "Tdew (degC)",
    "VPact (mbar)",
    "VPmax (mbar)",
    "max. wv (m/s)"
]

# Le fichier original contient une observation toutes les 10 minutes.
# Une observation toutes les 6 lignes correspond à environ une heure.
SAMPLING_RATE = 6

# Historique : 5 jours, soit 120 observations horaires.
DAYS_PAST = 5
SEQUENCE_LENGTH = 24 * DAYS_PAST

# Prévision : une heure après la dernière observation historique.
FORECAST_OFFSET = SEQUENCE_LENGTH

# Pas de création des séquences pour limiter la mémoire.
SEQUENCE_STRIDE = 3


# ============================================================
# 2. CHARGEMENT AUTOMATIQUE DU DATASET
# ============================================================

@st.cache_data(show_spinner=False)
def load_data(url):

    df = pd.read_csv(url, low_memory=False)

    if "Date Time" not in df.columns:
        raise ValueError(
            "La colonne 'Date Time' est absente du fichier."
        )

    if TARGET not in df.columns:
        raise ValueError(
            f"La colonne cible '{TARGET}' est absente du fichier."
        )

    # Conversion des dates
    df["Date Time"] = pd.to_datetime(
        df["Date Time"],
        format="mixed",
        errors="coerce"
    )

    # Suppression des dates invalides
    df = df.dropna(subset=["Date Time"])

    # Index temporel
    df = df.set_index("Date Time").sort_index()

    # Suppression des doublons de dates
    df = df[~df.index.duplicated(keep="first")]

    # Conversion des variables en numérique
    df = df.apply(
        pd.to_numeric,
        errors="coerce"
    )

    # Suppression des variables inutiles
    df = df.drop(
        columns=COLS_DROP,
        errors="ignore"
    )

    # Suppression des colonnes entièrement vides
    df = df.dropna(
        axis=1,
        how="all"
    )

    # Vérification de la cible
    if TARGET not in df.columns:
        raise ValueError(
            f"La variable '{TARGET}' n'est pas disponible."
        )

    # Suppression des lignes sans température
    df = df.dropna(
        subset=[TARGET]
    )

    # Interpolation temporelle des autres variables numériques
    df = df.interpolate(
        method="time",
        limit_direction="both"
    )

    # Compléter les éventuelles valeurs restantes
    df = df.ffill().bfill()

    # Vérifier les valeurs infinies
    df = df.replace(
        [np.inf, -np.inf],
        np.nan
    )

    # Suppression des lignes encore incomplètes
    df = df.dropna()

    if len(df) < 1000:
        raise ValueError(
            "Le dataset contient trop peu de données "
            "pour entraîner les modèles."
        )

    if df.shape[1] < 2:
        raise ValueError(
            "Le dataset doit contenir plusieurs variables "
            "météorologiques."
        )

    return df


# ============================================================
# 3. CRÉATION DES SÉQUENCES TEMPORELLES
# ============================================================

def create_sequences(
    data,
    target,
    sequence_length,
    offset,
    stride=3
):

    X = []
    y = []

    for start in range(
        0,
        len(data) - offset,
        stride
    ):

        target_index = start + offset

        sequence = data[
            start:start + sequence_length
        ]

        if len(sequence) != sequence_length:
            continue

        X.append(sequence)

        y.append(
            target[target_index]
        )

    return (
        np.asarray(X, dtype=np.float32),
        np.asarray(y, dtype=np.float32)
    )


# ============================================================
# 4. PRÉPARATION DES DONNÉES
# ============================================================

def prepare_data(df):

    # Échantillonnage horaire
    df_hourly = df.iloc[::SAMPLING_RATE].copy()

    if len(df_hourly) <= SEQUENCE_LENGTH * 3:
        raise ValueError(
            "Pas assez d'observations horaires pour créer "
            "les séquences d'entraînement, validation et test."
        )

    columns = df_hourly.columns.tolist()

    # Variables et cible
    X = df_hourly.values.astype(np.float32)

    y = df_hourly[TARGET].values.astype(np.float32)

    # Découpage chronologique 60 / 20 / 20
    split_1 = int(len(X) * 0.60)
    split_2 = int(len(X) * 0.80)

    X_train = X[:split_1]
    X_val = X[split_1:split_2]
    X_test = X[split_2:]

    y_train = y[:split_1]
    y_val = y[split_1:split_2]
    y_test = y[split_2:]

    # Normalisation calculée uniquement sur l'entraînement
    minimum = X_train.min(axis=0)
    maximum = X_train.max(axis=0)

    scale = maximum - minimum

    # Éviter les divisions par zéro
    scale[scale == 0] = 1.0

    X_train_norm = (
        X_train - minimum
    ) / scale

    X_val_norm = (
        X_val - minimum
    ) / scale

    X_test_norm = (
        X_test - minimum
    ) / scale

    # Création des séquences
    X_train_seq, y_train_seq = create_sequences(
        X_train_norm,
        y_train,
        SEQUENCE_LENGTH,
        FORECAST_OFFSET,
        SEQUENCE_STRIDE
    )

    X_val_seq, y_val_seq = create_sequences(
        X_val_norm,
        y_val,
        SEQUENCE_LENGTH,
        FORECAST_OFFSET,
        SEQUENCE_STRIDE
    )

    X_test_seq, y_test_seq = create_sequences(
        X_test_norm,
        y_test,
        SEQUENCE_LENGTH,
        FORECAST_OFFSET,
        SEQUENCE_STRIDE
    )

    if min(
        len(X_train_seq),
        len(X_val_seq),
        len(X_test_seq)
    ) == 0:

        raise ValueError(
            "Impossible de créer les séquences. "
            "Vérifie la quantité de données disponible."
        )

    return (
        X_train_seq,
        y_train_seq,
        X_val_seq,
        y_val_seq,
        X_test_seq,
        y_test_seq,
        minimum,
        scale,
        columns,
        df_hourly
    )


# ============================================================
# 5. CONSTRUCTION DES MODÈLES
# ============================================================

def create_model(model_name, input_shape):

    model = Sequential()

    model.add(
        Input(shape=input_shape)
    )

    if model_name == "Neurone simple":

        model.add(Flatten())

        model.add(
            Dense(1, activation="linear")
        )

    elif model_name == "Réseau dense":

        model.add(Flatten())

        model.add(
            Dense(64, activation="relu")
        )

        model.add(
            Dense(100, activation="relu")
        )

        model.add(
            Dense(100, activation="relu")
        )

        model.add(
            Dense(16, activation="relu")
        )

        model.add(
            Dense(1, activation="linear")
        )

    elif model_name == "CNN 1D":

        model.add(
            Conv1D(
                25,
                kernel_size=4,
                activation="relu"
            )
        )

        model.add(
            MaxPooling1D(pool_size=2)
        )

        model.add(
            Conv1D(
                16,
                kernel_size=4,
                activation="relu"
            )
        )

        model.add(
            MaxPooling1D(pool_size=2)
        )

        model.add(
            Dropout(0.3)
        )

        model.add(Flatten())

        model.add(
            Dense(30, activation="relu")
        )

        model.add(
            Dense(30, activation="relu")
        )

        model.add(
            Dense(1, activation="linear")
        )

    elif model_name == "RNN":

        model.add(
            SimpleRNN(
                10,
                return_sequences=True
            )
        )

        model.add(
            SimpleRNN(10)
        )

        model.add(
            Dense(1, activation="linear")
        )

    elif model_name == "LSTM":

        model.add(
            LSTM(
                10,
                return_sequences=True
            )
        )

        model.add(
            LSTM(10)
        )

        model.add(
            Dense(1, activation="linear")
        )

    elif model_name == "GRU":

        model.add(
            GRU(
                10,
                return_sequences=True
            )
        )

        model.add(
            GRU(10)
        )

        model.add(
            Dense(1, activation="linear")
        )

    model.compile(
        optimizer="adam",
        loss="mae",
        metrics=["mae"]
    )

    return model


# ============================================================
# 6. ENTRAÎNEMENT ET ÉVALUATION
# ============================================================

def train_models(df, epochs):

    (
        X_train,
        y_train,
        X_val,
        y_val,
        X_test,
        y_test,
        minimum,
        scale,
        columns,
        df_hourly
    ) = prepare_data(df)

    target_index = columns.index(TARGET)

    # --------------------------------------------------------
    # Modèle naïf : dernière température connue
    # --------------------------------------------------------

    naive_predictions = (
        X_test[:, -1, target_index] * scale[target_index]
        + minimum[target_index]
    )

    naive_mae = mean_absolute_error(
        y_test,
        naive_predictions
    )

    # --------------------------------------------------------
    # Modèles à entraîner
    # --------------------------------------------------------

    model_names = [
        "Neurone simple",
        "Réseau dense",
        "CNN 1D",
        "RNN",
        "LSTM",
        "GRU"
    ]

    models = {}
    histories = {}
    predictions = {}
    results = {}

    progress = st.progress(0)

    status = st.empty()

    # --------------------------------------------------------
    # Entraînement successif
    # --------------------------------------------------------

    for i, name in enumerate(model_names):

        status.write(
            f"Entraînement du modèle : **{name}**"
        )

        # Reproductibilité
        tf.keras.utils.set_random_seed(42 + i)

        tf.keras.backend.clear_session()

        model = create_model(
            name,
            X_train.shape[1:]
        )

        early_stop = EarlyStopping(
            monitor="val_loss",
            patience=2,
            restore_best_weights=True
        )

        history = model.fit(
            X_train,
            y_train,
            validation_data=(X_val, y_val),
            epochs=epochs,
            batch_size=128,
            callbacks=[early_stop],
            verbose=0
        )

        # Prédictions
        y_pred = model.predict(
            X_test,
            verbose=0
        ).reshape(-1)

        # MAE
        mae = mean_absolute_error(
            y_test,
            y_pred
        )

        models[name] = model
        histories[name] = history
        predictions[name] = y_pred
        results[name] = mae

        progress.progress(
            (i + 1) / len(model_names)
        )

    status.success(
        "Entraînement des six modèles terminé !"
    )

    # Ajout du modèle de référence
    results["Modèle naïf"] = naive_mae

    # Meilleur réseau de neurones
    best_name = min(
        model_names,
        key=lambda name: results[name]
    )

    return {
        "models": models,
        "histories": histories,
        "predictions": predictions,
        "results": results,
        "y_test": y_test,
        "naive_predictions": naive_predictions,
        "best_name": best_name,
        "df_hourly": df_hourly,
        "minimum": minimum,
        "scale": scale,
        "columns": columns
    }


# ============================================================
# 7. CHARGEMENT AUTOMATIQUE
# ============================================================

st.sidebar.header("📂 Source des données")

st.sidebar.success(
    "Dataset chargé automatiquement depuis GitHub."
)

st.sidebar.caption(
    "Jena Climate — 2009 à 2016"
)

st.sidebar.markdown("---")

# Nombre d'époques
epochs = st.sidebar.slider(
    "Nombre d'époques",
    min_value=1,
    max_value=10,
    value=3
)

st.sidebar.caption(
    "Tu peux augmenter le nombre d'époques "
    "pour approfondir l'entraînement."
)

# Chargement des données
try:

    with st.spinner(
        "Chargement du dataset Jena Climate..."
    ):

        dataset = load_data(DATA_URL)

except Exception as error:

    st.error(
        f"Erreur lors du chargement du dataset : {error}"
    )

    st.info(
        "Vérifie que le fichier CSV est accessible sur GitHub "
        "et que le lien Raw est correct."
    )

    st.stop()


# ============================================================
# 8. MENU DE NAVIGATION
# ============================================================

st.sidebar.markdown("---")

st.sidebar.title("🌦️ Navigation")

page = st.sidebar.radio(
    "Choisir une page",
    [
        "Accueil",
        "Exploration des données",
        "Visualisations",
        "Entraînement des modèles",
        "Prédictions",
        "Téléchargement"
    ],
    key="navigation"
)


# ============================================================
# 9. PAGE ACCUEIL
# ============================================================

if page == "Accueil":

    st.header(
        "Bienvenue dans Jena Climate 🌤️"
    )

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Nombre d'observations",
        f"{len(dataset):,}"
    )

    col2.metric(
        "Nombre de variables",
        len(dataset.columns)
    )

    col3.metric(
        "Température moyenne",
        f"{dataset[TARGET].mean():.2f} °C"
    )

    st.markdown("---")

    st.subheader(
        "Présentation du projet"
    )

    st.write("""
    L'objectif de ce projet est de prévoir la température
    météorologique à partir des observations historiques.

    Les modèles utilisent les cinq jours précédents de données
    météorologiques pour estimer la température une heure
    après la dernière observation.

    **Les architectures étudiées :**

    - Neurone simple
    - Réseau dense
    - CNN 1D
    - RNN
    - LSTM
    - GRU

    Les performances sont comparées avec la MAE
    (Mean Absolute Error), exprimée en degrés Celsius.
    """)

    st.info(
        "Le dataset est chargé automatiquement depuis GitHub. "
        "Aucun import manuel n'est nécessaire."
    )

    st.markdown("### Comment utiliser l'application ?")

    st.write("1. Explore les données météorologiques.")
    st.write("2. Consulte les visualisations.")
    st.write("3. Lance l'entraînement des six modèles.")
    st.write("4. Compare les performances.")
    st.write("5. Consulte les prévisions et télécharge les résultats.")


# ============================================================
# 10. EXPLORATION DES DONNÉES
# ============================================================

elif page == "Exploration des données":

    st.header("📊 Exploration des données")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Nombre de lignes",
        f"{len(dataset):,}"
    )

    col2.metric(
        "Nombre de variables",
        len(dataset.columns)
    )

    col3.metric(
        "Température moyenne",
        f"{dataset[TARGET].mean():.2f} °C"
    )

    st.markdown("---")

    st.subheader("Aperçu du dataset")

    st.dataframe(
        dataset.head(20),
        use_container_width=True
    )

    st.subheader("Types des variables")

    info_df = pd.DataFrame({
        "Colonne": dataset.columns,
        "Type": dataset.dtypes.astype(str).values
    })

    st.dataframe(
        info_df,
        use_container_width=True
    )

    st.subheader("Statistiques descriptives")

    st.dataframe(
        dataset.describe().T,
        use_container_width=True
    )

    st.subheader("Valeurs manquantes")

    missing = (
        dataset.isna()
        .sum()
        .reset_index()
    )

    missing.columns = [
        "Variable",
        "Valeurs manquantes"
    ]

    st.dataframe(
        missing,
        use_container_width=True
    )

    st.subheader("Période couverte")

    st.write(
        f"Du **{dataset.index.min()}** "
        f"au **{dataset.index.max()}**"
    )


# ============================================================
# 11. VISUALISATIONS
# ============================================================

elif page == "Visualisations":

    st.header("📈 Visualisations")

    # --------------------------------------------------------
    # Évolution de la température
    # --------------------------------------------------------

    st.subheader(
        "Évolution de la température"
    )

    fig, ax = plt.subplots(figsize=(14, 5))

    dataset[TARGET].tail(7200).plot(
        ax=ax
    )

    ax.set_title(
        "Évolution de la température au cours du temps"
    )

    ax.set_xlabel("Date")
    ax.set_ylabel("Température (°C)")

    st.pyplot(fig)
    plt.close(fig)

    # --------------------------------------------------------
    # Distribution des températures
    # --------------------------------------------------------

    st.subheader(
        "Distribution des températures"
    )

    fig, ax = plt.subplots(figsize=(10, 4))

    sns.histplot(
        dataset[TARGET],
        bins=50,
        kde=True,
        ax=ax
    )

    ax.set_xlabel("Température (°C)")
    ax.set_ylabel("Fréquence")

    st.pyplot(fig)
    plt.close(fig)

    # --------------------------------------------------------
    # Température par mois
    # --------------------------------------------------------

    st.subheader(
        "Température moyenne par mois"
    )

    monthly_temperature = (
        dataset[TARGET]
        .resample("ME")
        .mean()
    )

    fig, ax = plt.subplots(figsize=(14, 4))

    monthly_temperature.plot(
        ax=ax
    )

    ax.set_xlabel("Date")
    ax.set_ylabel("Température moyenne (°C)")

    st.pyplot(fig)
    plt.close(fig)

    # --------------------------------------------------------
    # Matrice de corrélation
    # --------------------------------------------------------

    st.subheader(
        "Matrice de corrélation"
    )

    numeric_data = dataset.select_dtypes(
        include=np.number
    )

    fig, ax = plt.subplots(figsize=(14, 8))

    sns.heatmap(
        numeric_data.corr(),
        cmap="coolwarm",
        center=0,
        ax=ax
    )

    st.pyplot(fig)
    plt.close(fig)

    # --------------------------------------------------------
    # Corrélations avec la température
    # --------------------------------------------------------

    st.subheader(
        "Corrélation des variables avec la température"
    )

    correlations = (
        numeric_data.corr()[TARGET]
        .drop(TARGET)
        .sort_values(ascending=False)
    )

    fig, ax = plt.subplots(figsize=(10, 5))

    correlations.plot.bar(
        ax=ax
    )

    ax.set_ylabel(
        "Coefficient de corrélation"
    )

    ax.tick_params(
        axis="x",
        rotation=45
    )

    st.pyplot(fig)
    plt.close(fig)


# ============================================================
# 12. ENTRAÎNEMENT DES MODÈLES
# ============================================================

elif page == "Entraînement des modèles":

    st.header(
        "🤖 Entraînement et comparaison des modèles"
    )

    st.write("""
    Les données sont divisées chronologiquement :

    - 60 % pour l'entraînement.
    - 20 % pour la validation.
    - 20 % pour le test.

    Chaque modèle utilise cinq jours d'historique
    pour prévoir la température une heure plus tard.
    """)

    st.info(
        "L'entraînement des six architectures peut prendre "
        "plusieurs minutes selon ton ordinateur."
    )

    st.write(
        f"Nombre d'époques sélectionné : **{epochs}**"
    )

    if st.button(
        "🚀 Lancer l'entraînement",
        type="primary",
        use_container_width=True
    ):

        try:

            with st.spinner(
                "Entraînement des modèles en cours..."
            ):

                results_bundle = train_models(
                    dataset,
                    epochs
                )

            # Sauvegarder les résultats dans la session
            st.session_state["training_results"] = results_bundle

            st.success(
                "Tous les modèles ont été entraînés avec succès !"
            )

        except Exception as error:

            st.error(
                f"Erreur pendant l'entraînement : {error}"
            )

    # --------------------------------------------------------
    # Affichage des résultats
    # --------------------------------------------------------

    if "training_results" in st.session_state:

        bundle = st.session_state["training_results"]

        results = bundle["results"]

        st.markdown("---")

        st.subheader(
            "Performances des modèles"
        )

        results_df = pd.DataFrame(
            list(results.items()),
            columns=["Modèle", "MAE"]
        ).sort_values(
            "MAE"
        )

        st.dataframe(
            results_df,
            use_container_width=True
        )

        best_name = bundle["best_name"]

        st.success(
            f"Meilleur réseau de neurones : {best_name} "
            f"(MAE : {results[best_name]:.3f} °C)"
        )

        naive_mae = results["Modèle naïf"]

        st.metric(
            "MAE du modèle naïf",
            f"{naive_mae:.3f} °C"
        )

        if results[best_name] < naive_mae:

            st.success(
                "Le meilleur réseau de neurones surpasse "
                "le modèle naïf sur le jeu de test."
            )

        else:

            st.warning(
                "Le meilleur réseau de neurones ne surpasse "
                "pas encore le modèle naïf. "
                "Une amélioration des architectures ou des variables "
                "peut être nécessaire."
            )

        # ----------------------------------------------------
        # Graphique de comparaison
        # ----------------------------------------------------

        st.subheader(
            "Comparaison des MAE"
        )

        fig, ax = plt.subplots(figsize=(10, 5))

        sns.barplot(
            data=results_df,
            x="MAE",
            y="Modèle",
            ax=ax
        )

        ax.set_title(
            "Comparaison des modèles (MAE en °C)"
        )

        st.pyplot(fig)
        plt.close(fig)

        # ----------------------------------------------------
        # Courbes d'apprentissage
        # ----------------------------------------------------

        st.subheader(
            "Courbes d'apprentissage"
        )

        histories = bundle["histories"]

        selected_model = st.selectbox(
            "Choisir un modèle",
            list(histories.keys()),
            key="history_model"
        )

        history = histories[selected_model]

        fig, ax = plt.subplots(figsize=(10, 4))

        ax.plot(
            history.history["loss"],
            label="Entraînement"
        )

        ax.plot(
            history.history["val_loss"],
            label="Validation"
        )

        ax.set_title(
            f"Évolution de la MAE - {selected_model}"
        )

        ax.set_xlabel("Époque")
        ax.set_ylabel("MAE")

        ax.legend()

        st.pyplot(fig)
        plt.close(fig)


# ============================================================
# 13. PRÉDICTIONS
# ============================================================

elif page == "Prédictions":

    st.header(
        "🌡️ Températures réelles et prédites"
    )

    if "training_results" not in st.session_state:

        st.warning(
            "Lance d'abord l'entraînement des modèles."
        )

    else:

        bundle = st.session_state["training_results"]

        models = bundle["models"]
        predictions = bundle["predictions"]
        y_test = bundle["y_test"]
        naive_predictions = bundle["naive_predictions"]

        model_options = list(models.keys()) + [
            "Modèle naïf"
        ]

        selected_model = st.selectbox(
            "Sélectionner un modèle",
            model_options,
            key="prediction_model"
        )

        if selected_model == "Modèle naïf":

            y_pred = naive_predictions

        else:

            y_pred = predictions[selected_model]

        mae = mean_absolute_error(
            y_test,
            y_pred
        )

        st.metric(
            "Erreur absolue moyenne (MAE)",
            f"{mae:.3f} °C"
        )

        # ----------------------------------------------------
        # Graphique des températures
        # ----------------------------------------------------

        st.subheader(
            "Températures réelles et prédites"
        )

        fig, ax = plt.subplots(figsize=(14, 5))

        ax.plot(
            y_test[:300],
            label="Températures réelles"
        )

        ax.plot(
            y_pred[:300],
            label="Températures prédites"
        )

        ax.set_title(
            f"Prédictions - {selected_model}"
        )

        ax.set_xlabel("Observations")
        ax.set_ylabel("Température (°C)")

        ax.legend()

        st.pyplot(fig)
        plt.close(fig)

        # ----------------------------------------------------
        # Tableau des prédictions
        # ----------------------------------------------------

        prediction_df = pd.DataFrame({
            "Température réelle": y_test,
            "Température prédite": y_pred,
            "Erreur absolue": np.abs(y_test - y_pred)
        })

        st.subheader(
            "Aperçu des prédictions"
        )

        st.dataframe(
            prediction_df.head(30),
            use_container_width=True
        )

        # ----------------------------------------------------
        # Prévision à partir des dernières observations
        # ----------------------------------------------------

        st.markdown("---")

        st.subheader(
            "Prévision à partir des dernières observations"
        )

        st.write(
            "Le modèle utilise les cinq derniers jours de données "
            "disponibles pour estimer la température une heure "
            "après la dernière observation."
        )

        selected_forecast_model = st.selectbox(
            "Modèle pour la prévision",
            list(models.keys()),
            key="future_forecast_model"
        )

        df_hourly = bundle["df_hourly"]

        minimum = bundle["minimum"]
        scale = bundle["scale"]
        columns = bundle["columns"]

        latest_data = df_hourly.values.astype(
            np.float32
        )

        latest_sequence = latest_data[
            -SEQUENCE_LENGTH:
        ]

        latest_sequence_norm = (
            latest_sequence - minimum
        ) / scale

        latest_sequence_norm = np.expand_dims(
            latest_sequence_norm,
            axis=0
        )

        if st.button(
            "🌤️ Calculer la prochaine température",
            use_container_width=True
        ):

            selected_model_object = models[
                selected_forecast_model
            ]

            forecast_scaled = selected_model_object.predict(
                latest_sequence_norm,
                verbose=0
            )[0][0]

            target_index = columns.index(TARGET)

            forecast_temperature = (
                forecast_scaled * scale[target_index]
                + minimum[target_index]
            )

            last_temperature = float(
                df_hourly[TARGET].iloc[-1]
            )

            last_date = df_hourly.index[-1]

            forecast_date = (
                last_date + pd.Timedelta(hours=1)
            )

            st.success(
                f"Température estimée : "
                f"{forecast_temperature:.2f} °C"
            )

            col1, col2 = st.columns(2)

            col1.metric(
                "Dernière température connue",
                f"{last_temperature:.2f} °C"
            )

            col2.metric(
                "Température prévue",
                f"{forecast_temperature:.2f} °C",
                delta=(
                    f"{forecast_temperature - last_temperature:+.2f} °C"
                )
            )

            st.write(
                f"**Dernière observation :** {last_date}"
            )

            st.write(
                f"**Échéance estimée :** {forecast_date}"
            )

            st.caption(
                "Cette prévision est une estimation issue du modèle. "
                "Elle ne constitue pas une prévision météorologique "
                "officielle."
            )

        # ----------------------------------------------------
        # Téléchargement des prédictions
        # ----------------------------------------------------

        st.markdown("---")

        csv_predictions = prediction_df.to_csv(
            index=False
        ).encode("utf-8-sig")

        st.download_button(
            "📥 Télécharger les prédictions CSV",
            data=csv_predictions,
            file_name="jena_climate_predictions.csv",
            mime="text/csv"
        )


# ============================================================
# 14. TÉLÉCHARGEMENT
# ============================================================

elif page == "Téléchargement":

    st.header(
        "📥 Télécharger les résultats"
    )

    # --------------------------------------------------------
    # Dataset nettoyé
    # --------------------------------------------------------

    st.subheader(
        "Dataset nettoyé"
    )

    csv_data = dataset.to_csv().encode(
        "utf-8-sig"
    )

    st.download_button(
        label="Télécharger le dataset CSV",
        data=csv_data,
        file_name="jena_climate_cleaned.csv",
        mime="text/csv"
    )

    st.markdown("---")

    # --------------------------------------------------------
    # Modèles entraînés
    # --------------------------------------------------------

    st.subheader(
        "Modèles TensorFlow"
    )

    if "training_results" not in st.session_state:

        st.warning(
            "Lance d'abord l'entraînement pour télécharger les modèles."
        )

    else:

        models = st.session_state[
            "training_results"
        ]["models"]

        results = st.session_state[
            "training_results"
        ]["results"]

        selected_model = st.selectbox(
            "Choisir le modèle à télécharger",
            list(models.keys()),
            key="download_model"
        )

        st.write(
            f"MAE du modèle : **{results[selected_model]:.3f} °C**"
        )

        if st.button(
            "Préparer le modèle à télécharger"
        ):

            try:

                with tempfile.TemporaryDirectory() as temp_dir:

                    model_path = os.path.join(
                        temp_dir,
                        "jena_climate_model.keras"
                    )

                    models[selected_model].save(
                        model_path
                    )

                    with open(
                        model_path,
                        "rb"
                    ) as file:

                        model_bytes = file.read()

                st.session_state[
                    "model_download_bytes"
                ] = model_bytes

                st.session_state[
                    "model_download_name"
                ] = (
                    selected_model
                    .lower()
                    .replace(" ", "_")
                    + ".keras"
                )

            except Exception as error:

                st.error(
                    f"Erreur lors de la sauvegarde : {error}"
                )

        if "model_download_bytes" in st.session_state:

            st.download_button(
                label="📥 Télécharger le modèle .keras",
                data=st.session_state["model_download_bytes"],
                file_name=st.session_state["model_download_name"],
                mime="application/octet-stream"
            )


# ============================================================
# 15. PIED DE PAGE
# ============================================================

st.sidebar.markdown("---")

st.sidebar.caption(
    "Jena Climate — Deep Learning"
)

st.sidebar.caption(
    "CNN | RNN | LSTM | GRU"
)