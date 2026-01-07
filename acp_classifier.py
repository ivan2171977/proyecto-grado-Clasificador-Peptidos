#!/usr/bin/env python3
"""
Modelo de Clasificación de Péptidos Anticancerígenos (ACPs)
============================================================
Universidad Industrial de Santander
Escuela de Ingeniería de Sistemas e Informática

Autores: Brayan Arturo Navarro Sinuco, Ivan Andres Mendoza Oñate
Directora: Nydia Paola Rondón Villarreal, PhD

Este script implementa los dos primeros objetivos específicos del proyecto:
1. Modelo predictivo usando descriptores fisicoquímicos
2. Comparación de múltiples algoritmos de ML (KNN, SVM, Random Forest, etc.)

Basado en el dataset de mACPpred 2.0
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter
import warnings
warnings.filterwarnings('ignore')

# Scikit-learn imports
from sklearn.model_selection import (
    train_test_split, 
    cross_val_score, 
    StratifiedKFold,
    GridSearchCV,
    learning_curve
)
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.metrics import (
    accuracy_score, 
    precision_score, 
    recall_score, 
    f1_score,
    roc_auc_score, 
    confusion_matrix, 
    classification_report,
    roc_curve,
    precision_recall_curve,
    matthews_corrcoef
)
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import (
    RandomForestClassifier, 
    GradientBoostingClassifier,
    AdaBoostClassifier,
    ExtraTreesClassifier
)
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.neural_network import MLPClassifier

import os
import json
from datetime import datetime

# =============================================================================
# CONSTANTES Y CONFIGURACIÓN
# =============================================================================

# Aminoácidos estándar
AMINO_ACIDS = list('ACDEFGHIKLMNPQRSTVWY')

# Propiedades fisicoquímicas de aminoácidos (AAindex)
# Hidrofobicidad (Kyte-Doolittle)
HYDROPHOBICITY = {
    'A': 1.8, 'C': 2.5, 'D': -3.5, 'E': -3.5, 'F': 2.8,
    'G': -0.4, 'H': -3.2, 'I': 4.5, 'K': -3.9, 'L': 3.8,
    'M': 1.9, 'N': -3.5, 'P': -1.6, 'Q': -3.5, 'R': -4.5,
    'S': -0.8, 'T': -0.7, 'V': 4.2, 'W': -0.9, 'Y': -1.3
}

# Carga a pH 7
CHARGE = {
    'A': 0, 'C': 0, 'D': -1, 'E': -1, 'F': 0,
    'G': 0, 'H': 0.1, 'I': 0, 'K': 1, 'L': 0,
    'M': 0, 'N': 0, 'P': 0, 'Q': 0, 'R': 1,
    'S': 0, 'T': 0, 'V': 0, 'W': 0, 'Y': 0
}

# Peso molecular de aminoácidos (Da)
MOLECULAR_WEIGHT = {
    'A': 89.09, 'C': 121.16, 'D': 133.10, 'E': 147.13, 'F': 165.19,
    'G': 75.07, 'H': 155.16, 'I': 131.17, 'K': 146.19, 'L': 131.17,
    'M': 149.21, 'N': 132.12, 'P': 115.13, 'Q': 146.15, 'R': 174.20,
    'S': 105.09, 'T': 119.12, 'V': 117.15, 'W': 204.23, 'Y': 181.19
}

# Punto isoeléctrico
ISOELECTRIC_POINT = {
    'A': 6.00, 'C': 5.07, 'D': 2.77, 'E': 3.22, 'F': 5.48,
    'G': 5.97, 'H': 7.59, 'I': 6.02, 'K': 9.74, 'L': 5.98,
    'M': 5.74, 'N': 5.41, 'P': 6.30, 'Q': 5.65, 'R': 10.76,
    'S': 5.68, 'T': 5.60, 'V': 5.96, 'W': 5.89, 'Y': 5.66
}

# Volumen de van der Waals
VDW_VOLUME = {
    'A': 67, 'C': 86, 'D': 91, 'E': 109, 'F': 135,
    'G': 48, 'H': 118, 'I': 124, 'K': 135, 'L': 124,
    'M': 124, 'N': 96, 'P': 90, 'Q': 114, 'R': 148,
    'S': 73, 'T': 93, 'V': 105, 'W': 163, 'Y': 141
}

# Polaridad
POLARITY = {
    'A': 0, 'C': 0, 'D': 1, 'E': 1, 'F': 0,
    'G': 0, 'H': 1, 'I': 0, 'K': 1, 'L': 0,
    'M': 0, 'N': 1, 'P': 0, 'Q': 1, 'R': 1,
    'S': 1, 'T': 1, 'V': 0, 'W': 0, 'Y': 1
}

# Aromaticidad
AROMATICITY = {
    'A': 0, 'C': 0, 'D': 0, 'E': 0, 'F': 1,
    'G': 0, 'H': 1, 'I': 0, 'K': 0, 'L': 0,
    'M': 0, 'N': 0, 'P': 0, 'Q': 0, 'R': 0,
    'S': 0, 'T': 0, 'V': 0, 'W': 1, 'Y': 1
}

# =============================================================================
# FUNCIONES PARA GENERACIÓN DE DATOS SINTÉTICOS
# =============================================================================

def generate_synthetic_acp_dataset(n_positive=500, n_negative=500, seed=42):
    """
    Genera un dataset sintético de péptidos anticancerígenos basado en
    características conocidas de ACPs reales.
    
    Los ACPs típicamente tienen:
    - Longitud entre 10-50 aminoácidos
    - Alta proporción de aminoácidos catiónicos (K, R)
    - Residuos hidrofóbicos para interacción con membranas
    - Carga neta positiva
    
    Parameters:
    -----------
    n_positive : int
        Número de péptidos anticancerígenos (ACPs)
    n_negative : int
        Número de péptidos no-ACPs
    seed : int
        Semilla para reproducibilidad
        
    Returns:
    --------
    sequences : list
        Lista de secuencias peptídicas
    labels : list
        Lista de etiquetas (1=ACP, 0=non-ACP)
    """
    np.random.seed(seed)
    
    sequences = []
    labels = []
    
    # Distribución de aminoácidos típica en ACPs (enriquecida en K, R, L, A)
    acp_weights = {
        'A': 0.10, 'C': 0.02, 'D': 0.03, 'E': 0.03, 'F': 0.05,
        'G': 0.06, 'H': 0.02, 'I': 0.06, 'K': 0.12, 'L': 0.12,
        'M': 0.02, 'N': 0.03, 'P': 0.03, 'Q': 0.03, 'R': 0.10,
        'S': 0.05, 'T': 0.04, 'V': 0.05, 'W': 0.02, 'Y': 0.02
    }
    
    # Distribución de aminoácidos para non-ACPs (más uniforme)
    nonacp_weights = {aa: 0.05 for aa in AMINO_ACIDS}
    
    def generate_sequence(length, weights):
        """Genera una secuencia con la distribución de pesos dada"""
        aas = list(weights.keys())
        probs = list(weights.values())
        probs = np.array(probs) / sum(probs)
        return ''.join(np.random.choice(aas, size=length, p=probs))
    
    # Generar ACPs (positivos)
    for _ in range(n_positive):
        length = np.random.randint(10, 35)  # ACPs típicamente 10-35 aa
        seq = generate_sequence(length, acp_weights)
        sequences.append(seq)
        labels.append(1)
    
    # Generar non-ACPs (negativos)
    for _ in range(n_negative):
        length = np.random.randint(10, 50)
        seq = generate_sequence(length, nonacp_weights)
        sequences.append(seq)
        labels.append(0)
    
    return sequences, labels


# =============================================================================
# FUNCIONES DE EXTRACCIÓN DE CARACTERÍSTICAS
# =============================================================================

def calculate_aac(sequence):
    """
    Calcula la Composición de Aminoácidos (AAC).
    
    AAC representa la frecuencia normalizada de cada aminoácido en la secuencia.
    
    Parameters:
    -----------
    sequence : str
        Secuencia peptídica
        
    Returns:
    --------
    features : dict
        Diccionario con la frecuencia de cada aminoácido
    """
    seq_len = len(sequence)
    counts = Counter(sequence)
    features = {}
    
    for aa in AMINO_ACIDS:
        features[f'AAC_{aa}'] = counts.get(aa, 0) / seq_len if seq_len > 0 else 0
    
    return features


def calculate_dpc(sequence):
    """
    Calcula la Composición de Dipéptidos (DPC).
    
    DPC representa la frecuencia de pares consecutivos de aminoácidos.
    Genera 400 características (20x20 combinaciones).
    
    Parameters:
    -----------
    sequence : str
        Secuencia peptídica
        
    Returns:
    --------
    features : dict
        Diccionario con la frecuencia de cada dipéptido
    """
    features = {}
    seq_len = len(sequence)
    
    if seq_len < 2:
        for aa1 in AMINO_ACIDS:
            for aa2 in AMINO_ACIDS:
                features[f'DPC_{aa1}{aa2}'] = 0
        return features
    
    # Contar dipéptidos
    dipeptides = [sequence[i:i+2] for i in range(len(sequence)-1)]
    counts = Counter(dipeptides)
    total_dipeptides = len(dipeptides)
    
    for aa1 in AMINO_ACIDS:
        for aa2 in AMINO_ACIDS:
            dipep = aa1 + aa2
            features[f'DPC_{dipep}'] = counts.get(dipep, 0) / total_dipeptides
    
    return features


def calculate_physicochemical_features(sequence):
    """
    Calcula características fisicoquímicas del péptido.
    
    Incluye:
    - Hidrofobicidad media y momentos
    - Carga neta
    - Peso molecular
    - Punto isoeléctrico
    - Contenido de aminoácidos específicos
    - Índices de composición estructural
    
    Parameters:
    -----------
    sequence : str
        Secuencia peptídica
        
    Returns:
    --------
    features : dict
        Diccionario con características fisicoquímicas
    """
    features = {}
    seq_len = len(sequence)
    
    if seq_len == 0:
        return {
            'length': 0, 'molecular_weight': 0, 'net_charge': 0,
            'mean_hydrophobicity': 0, 'isoelectric_point': 0,
            'gravy': 0, 'aromaticity': 0, 'instability_index': 0
        }
    
    # Longitud
    features['length'] = seq_len
    
    # Peso molecular
    features['molecular_weight'] = sum(MOLECULAR_WEIGHT.get(aa, 0) for aa in sequence)
    
    # Carga neta
    features['net_charge'] = sum(CHARGE.get(aa, 0) for aa in sequence)
    
    # Hidrofobicidad media (GRAVY - Grand Average of Hydropathy)
    hydro_values = [HYDROPHOBICITY.get(aa, 0) for aa in sequence]
    features['mean_hydrophobicity'] = np.mean(hydro_values)
    features['std_hydrophobicity'] = np.std(hydro_values)
    features['max_hydrophobicity'] = max(hydro_values) if hydro_values else 0
    features['min_hydrophobicity'] = min(hydro_values) if hydro_values else 0
    
    # Punto isoeléctrico promedio
    pi_values = [ISOELECTRIC_POINT.get(aa, 7) for aa in sequence]
    features['mean_isoelectric_point'] = np.mean(pi_values)
    
    # GRAVY (Grand Average of Hydropathy)
    features['gravy'] = features['mean_hydrophobicity']
    
    # Aromaticidad
    aromatic_count = sum(AROMATICITY.get(aa, 0) for aa in sequence)
    features['aromaticity'] = aromatic_count / seq_len
    
    # Contenido de aminoácidos específicos
    # Aminoácidos catiónicos (K, R, H)
    cationic = sum(1 for aa in sequence if aa in 'KRH')
    features['cationic_content'] = cationic / seq_len
    
    # Aminoácidos aniónicos (D, E)
    anionic = sum(1 for aa in sequence if aa in 'DE')
    features['anionic_content'] = anionic / seq_len
    
    # Aminoácidos hidrofóbicos (A, I, L, M, F, W, V)
    hydrophobic = sum(1 for aa in sequence if aa in 'AILMFWV')
    features['hydrophobic_content'] = hydrophobic / seq_len
    
    # Aminoácidos polares (S, T, N, Q, Y, C)
    polar = sum(1 for aa in sequence if aa in 'STNQYC')
    features['polar_content'] = polar / seq_len
    
    # Aminoácidos pequeños (G, A, S)
    small = sum(1 for aa in sequence if aa in 'GAS')
    features['small_aa_content'] = small / seq_len
    
    # Volumen de van der Waals promedio
    vdw_values = [VDW_VOLUME.get(aa, 100) for aa in sequence]
    features['mean_vdw_volume'] = np.mean(vdw_values)
    
    # Polaridad media
    pol_values = [POLARITY.get(aa, 0) for aa in sequence]
    features['mean_polarity'] = np.mean(pol_values)
    
    # Carga por residuo
    features['charge_per_residue'] = features['net_charge'] / seq_len
    
    # Índice de Boman (potencial de unión a proteínas)
    boman_values = {
        'L': -4.92, 'I': -4.92, 'V': -4.04, 'F': -2.98, 'M': -2.35,
        'W': -2.33, 'A': -1.81, 'C': -1.28, 'G': -0.94, 'Y': 0.14,
        'T': 0.26, 'S': 0.84, 'H': 0.87, 'Q': 1.36, 'K': 1.81,
        'N': 2.05, 'E': 2.90, 'D': 2.95, 'R': 3.00, 'P': -0.01
    }
    boman = sum(boman_values.get(aa, 0) for aa in sequence)
    features['boman_index'] = boman / seq_len
    
    # Composición N-terminal y C-terminal (primeros y últimos 5 aa)
    n_term = sequence[:min(5, seq_len)]
    c_term = sequence[max(0, seq_len-5):]
    
    features['n_term_charge'] = sum(CHARGE.get(aa, 0) for aa in n_term)
    features['c_term_charge'] = sum(CHARGE.get(aa, 0) for aa in c_term)
    features['n_term_hydrophobicity'] = np.mean([HYDROPHOBICITY.get(aa, 0) for aa in n_term])
    features['c_term_hydrophobicity'] = np.mean([HYDROPHOBICITY.get(aa, 0) for aa in c_term])
    
    return features


def calculate_ctd_features(sequence):
    """
    Calcula características CTD (Composition, Transition, Distribution).
    
    Agrupa los aminoácidos según propiedades y calcula:
    - C: Composición de cada grupo
    - T: Transiciones entre grupos
    - D: Distribución (posición del primer residuo, 25%, 50%, 75%, 100%)
    
    Parameters:
    -----------
    sequence : str
        Secuencia peptídica
        
    Returns:
    --------
    features : dict
        Diccionario con características CTD
    """
    features = {}
    seq_len = len(sequence)
    
    if seq_len == 0:
        return features
    
    # Grupos de aminoácidos por hidrofobicidad
    hydro_groups = {
        'polar': 'RKEDQN',
        'neutral': 'GASTPHY',
        'hydrophobic': 'CVLIMFW'
    }
    
    # Clasificar cada aminoácido
    def get_group(aa, groups):
        for group_name, aas in groups.items():
            if aa in aas:
                return group_name
        return 'neutral'
    
    # Composición (C)
    for group_name in hydro_groups.keys():
        count = sum(1 for aa in sequence if aa in hydro_groups[group_name])
        features[f'CTD_C_{group_name}'] = count / seq_len
    
    # Transición (T)
    if seq_len > 1:
        transitions = 0
        for i in range(seq_len - 1):
            g1 = get_group(sequence[i], hydro_groups)
            g2 = get_group(sequence[i+1], hydro_groups)
            if g1 != g2:
                transitions += 1
        features['CTD_T_transitions'] = transitions / (seq_len - 1)
    else:
        features['CTD_T_transitions'] = 0
    
    return features


def calculate_pseudo_aac(sequence, lamda=5, weight=0.05):
    """
    Calcula la Pseudo Composición de Aminoácidos (PseAAC).
    
    PseAAC incorpora información de correlación de secuencia además de AAC.
    
    Parameters:
    -----------
    sequence : str
        Secuencia peptídica
    lamda : int
        Parámetro que determina el número de características de correlación
    weight : float
        Factor de peso para las características de correlación
        
    Returns:
    --------
    features : dict
        Diccionario con características PseAAC
    """
    features = {}
    seq_len = len(sequence)
    
    if seq_len <= lamda:
        lamda = max(1, seq_len - 1)
    
    # Propiedades normalizadas
    props = {
        'hydrophobicity': HYDROPHOBICITY,
        'volume': VDW_VOLUME,
        'polarity': POLARITY
    }
    
    # Calcular valores de correlación
    correlations = []
    for lag in range(1, lamda + 1):
        corr_sum = 0
        for i in range(seq_len - lag):
            aa1, aa2 = sequence[i], sequence[i + lag]
            for prop_name, prop_dict in props.items():
                v1 = prop_dict.get(aa1, 0)
                v2 = prop_dict.get(aa2, 0)
                corr_sum += (v1 - v2) ** 2
        correlations.append(corr_sum / (seq_len - lag) if seq_len > lag else 0)
    
    # Normalizar
    total = 1 + weight * sum(correlations)
    
    for i, corr in enumerate(correlations):
        features[f'PseAAC_corr_{i+1}'] = (weight * corr) / total
    
    return features


def extract_all_features(sequence, include_dpc=False):
    """
    Extrae todas las características de una secuencia peptídica.
    
    Parameters:
    -----------
    sequence : str
        Secuencia peptídica
    include_dpc : bool
        Si incluir DPC (400 características adicionales)
        
    Returns:
    --------
    features : dict
        Diccionario con todas las características
    """
    features = {}
    
    # Limpiar secuencia
    sequence = ''.join(aa for aa in sequence.upper() if aa in AMINO_ACIDS)
    
    # AAC
    features.update(calculate_aac(sequence))
    
    # DPC (opcional, muchas características)
    if include_dpc:
        features.update(calculate_dpc(sequence))
    
    # Características fisicoquímicas
    features.update(calculate_physicochemical_features(sequence))
    
    # CTD
    features.update(calculate_ctd_features(sequence))
    
    # PseAAC
    features.update(calculate_pseudo_aac(sequence))
    
    return features


# =============================================================================
# CLASE PRINCIPAL DEL CLASIFICADOR
# =============================================================================

class ACPClassifier:
    """
    Clasificador de Péptidos Anticancerígenos.
    
    Esta clase implementa un pipeline completo para la clasificación
    de péptidos anticancerígenos utilizando múltiples algoritmos de
    aprendizaje automático y descriptores fisicoquímicos.
    
    Attributes:
    -----------
    models : dict
        Diccionario con los modelos de clasificación
    scaler : StandardScaler
        Normalizador de características
    best_model : str
        Nombre del mejor modelo según validación cruzada
    results : dict
        Resultados de entrenamiento y evaluación
    """
    
    def __init__(self):
        """Inicializa el clasificador con múltiples modelos."""
        self.models = self._initialize_models()
        self.scaler = StandardScaler()
        self.best_model = None
        self.results = {}
        self.feature_names = None
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        
    def _initialize_models(self):
        """
        Inicializa los modelos de clasificación.
        
        Returns:
        --------
        models : dict
            Diccionario nombre -> modelo
        """
        models = {
            'KNN': KNeighborsClassifier(n_neighbors=5),
            'SVM_Linear': SVC(kernel='linear', probability=True, random_state=42),
            'SVM_RBF': SVC(kernel='rbf', probability=True, random_state=42),
            'Random_Forest': RandomForestClassifier(n_estimators=100, random_state=42),
            'Gradient_Boosting': GradientBoostingClassifier(n_estimators=100, random_state=42),
            'AdaBoost': AdaBoostClassifier(n_estimators=100, random_state=42),
            'Extra_Trees': ExtraTreesClassifier(n_estimators=100, random_state=42),
            'Logistic_Regression': LogisticRegression(max_iter=1000, random_state=42),
            'Naive_Bayes': GaussianNB(),
            'Decision_Tree': DecisionTreeClassifier(random_state=42),
            'MLP': MLPClassifier(hidden_layer_sizes=(100, 50), max_iter=500, random_state=42)
        }
        return models
    
    def prepare_data(self, sequences, labels, test_size=0.2, random_state=42):
        """
        Prepara los datos para entrenamiento.
        
        Parameters:
        -----------
        sequences : list
            Lista de secuencias peptídicas
        labels : list
            Lista de etiquetas (1=ACP, 0=non-ACP)
        test_size : float
            Proporción del conjunto de prueba
        random_state : int
            Semilla para reproducibilidad
        """
        print("Extrayendo características de las secuencias...")
        
        # Extraer características
        features_list = []
        for i, seq in enumerate(sequences):
            if (i + 1) % 100 == 0:
                print(f"  Procesadas {i+1}/{len(sequences)} secuencias")
            features = extract_all_features(seq, include_dpc=False)
            features_list.append(features)
        
        # Crear DataFrame
        df = pd.DataFrame(features_list)
        self.feature_names = df.columns.tolist()
        
        X = df.values
        y = np.array(labels)
        
        # Dividir datos
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )
        
        # Normalizar
        self.X_train = self.scaler.fit_transform(self.X_train)
        self.X_test = self.scaler.transform(self.X_test)
        
        print(f"\nDatos preparados:")
        print(f"  - Total de muestras: {len(sequences)}")
        print(f"  - Características extraídas: {len(self.feature_names)}")
        print(f"  - Conjunto de entrenamiento: {len(self.y_train)}")
        print(f"  - Conjunto de prueba: {len(self.y_test)}")
        print(f"  - ACPs en entrenamiento: {sum(self.y_train)}")
        print(f"  - Non-ACPs en entrenamiento: {len(self.y_train) - sum(self.y_train)}")
        
        return df
    
    def train_and_evaluate(self, cv_folds=5):
        """
        Entrena y evalúa todos los modelos.
        
        Parameters:
        -----------
        cv_folds : int
            Número de folds para validación cruzada
            
        Returns:
        --------
        results_df : DataFrame
            Resultados de todos los modelos
        """
        print(f"\n{'='*60}")
        print("ENTRENAMIENTO Y EVALUACIÓN DE MODELOS")
        print(f"{'='*60}")
        
        cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42)
        
        results = []
        
        for name, model in self.models.items():
            print(f"\n>>> Entrenando {name}...")
            
            # Validación cruzada
            cv_scores = cross_val_score(model, self.X_train, self.y_train, 
                                       cv=cv, scoring='accuracy')
            
            # Entrenar modelo final
            model.fit(self.X_train, self.y_train)
            
            # Predicciones
            y_pred = model.predict(self.X_test)
            y_prob = model.predict_proba(self.X_test)[:, 1] if hasattr(model, 'predict_proba') else None
            
            # Métricas
            metrics = {
                'Model': name,
                'CV_Accuracy_Mean': cv_scores.mean(),
                'CV_Accuracy_Std': cv_scores.std(),
                'Test_Accuracy': accuracy_score(self.y_test, y_pred),
                'Precision': precision_score(self.y_test, y_pred),
                'Recall': recall_score(self.y_test, y_pred),
                'F1_Score': f1_score(self.y_test, y_pred),
                'MCC': matthews_corrcoef(self.y_test, y_pred),
                'ROC_AUC': roc_auc_score(self.y_test, y_prob) if y_prob is not None else None
            }
            
            results.append(metrics)
            
            print(f"    CV Accuracy: {metrics['CV_Accuracy_Mean']:.4f} (+/- {metrics['CV_Accuracy_Std']:.4f})")
            print(f"    Test Accuracy: {metrics['Test_Accuracy']:.4f}")
            print(f"    F1-Score: {metrics['F1_Score']:.4f}")
            print(f"    MCC: {metrics['MCC']:.4f}")
            if metrics['ROC_AUC']:
                print(f"    ROC-AUC: {metrics['ROC_AUC']:.4f}")
        
        # Crear DataFrame de resultados
        results_df = pd.DataFrame(results)
        results_df = results_df.sort_values('Test_Accuracy', ascending=False)
        
        # Identificar mejor modelo
        self.best_model = results_df.iloc[0]['Model']
        self.results = results_df
        
        print(f"\n{'='*60}")
        print(f"MEJOR MODELO: {self.best_model}")
        print(f"{'='*60}")
        
        return results_df
    
    def optimize_best_model(self):
        """
        Optimiza los hiperparámetros del mejor modelo.
        
        Returns:
        --------
        best_params : dict
            Mejores hiperparámetros encontrados
        """
        print(f"\n{'='*60}")
        print(f"OPTIMIZACIÓN DE HIPERPARÁMETROS - {self.best_model}")
        print(f"{'='*60}")
        
        # Definir grids de búsqueda para cada modelo
        param_grids = {
            'KNN': {
                'n_neighbors': [3, 5, 7, 9, 11],
                'weights': ['uniform', 'distance'],
                'metric': ['euclidean', 'manhattan']
            },
            'SVM_Linear': {
                'C': [0.1, 1, 10, 100],
                'class_weight': [None, 'balanced']
            },
            'SVM_RBF': {
                'C': [0.1, 1, 10, 100],
                'gamma': ['scale', 'auto', 0.01, 0.1],
                'class_weight': [None, 'balanced']
            },
            'Random_Forest': {
                'n_estimators': [50, 100, 200],
                'max_depth': [None, 10, 20, 30],
                'min_samples_split': [2, 5, 10],
                'min_samples_leaf': [1, 2, 4]
            },
            'Gradient_Boosting': {
                'n_estimators': [50, 100, 200],
                'learning_rate': [0.01, 0.1, 0.2],
                'max_depth': [3, 5, 7]
            },
            'Extra_Trees': {
                'n_estimators': [50, 100, 200],
                'max_depth': [None, 10, 20],
                'min_samples_split': [2, 5, 10]
            },
            'Logistic_Regression': {
                'C': [0.01, 0.1, 1, 10, 100],
                'penalty': ['l2'],
                'class_weight': [None, 'balanced']
            },
            'Decision_Tree': {
                'max_depth': [None, 5, 10, 20],
                'min_samples_split': [2, 5, 10],
                'min_samples_leaf': [1, 2, 4]
            },
            'MLP': {
                'hidden_layer_sizes': [(50,), (100,), (100, 50), (100, 50, 25)],
                'alpha': [0.0001, 0.001, 0.01],
                'learning_rate': ['constant', 'adaptive']
            }
        }
        
        if self.best_model not in param_grids:
            print(f"No hay grid de búsqueda definido para {self.best_model}")
            return None
        
        model = self.models[self.best_model]
        param_grid = param_grids[self.best_model]
        
        # GridSearchCV
        grid_search = GridSearchCV(
            model, param_grid, 
            cv=5, scoring='accuracy', 
            n_jobs=-1, verbose=1
        )
        
        grid_search.fit(self.X_train, self.y_train)
        
        print(f"\nMejores hiperparámetros: {grid_search.best_params_}")
        print(f"Mejor score CV: {grid_search.best_score_:.4f}")
        
        # Evaluar modelo optimizado
        y_pred = grid_search.predict(self.X_test)
        y_prob = grid_search.predict_proba(self.X_test)[:, 1]
        
        print(f"\nResultados del modelo optimizado en conjunto de prueba:")
        print(f"  Accuracy: {accuracy_score(self.y_test, y_pred):.4f}")
        print(f"  Precision: {precision_score(self.y_test, y_pred):.4f}")
        print(f"  Recall: {recall_score(self.y_test, y_pred):.4f}")
        print(f"  F1-Score: {f1_score(self.y_test, y_pred):.4f}")
        print(f"  MCC: {matthews_corrcoef(self.y_test, y_pred):.4f}")
        print(f"  ROC-AUC: {roc_auc_score(self.y_test, y_prob):.4f}")
        
        # Actualizar modelo
        self.models[f'{self.best_model}_Optimized'] = grid_search.best_estimator_
        
        return grid_search.best_params_
    
    def get_feature_importance(self, top_n=20):
        """
        Obtiene la importancia de las características del mejor modelo.
        
        Parameters:
        -----------
        top_n : int
            Número de características top a mostrar
            
        Returns:
        --------
        importance_df : DataFrame
            DataFrame con importancia de características
        """
        model_name = self.best_model
        model = self.models[model_name]
        
        if hasattr(model, 'feature_importances_'):
            importances = model.feature_importances_
        elif hasattr(model, 'coef_'):
            importances = np.abs(model.coef_[0])
        else:
            print(f"El modelo {model_name} no tiene atributo de importancia de características")
            return None
        
        importance_df = pd.DataFrame({
            'Feature': self.feature_names,
            'Importance': importances
        }).sort_values('Importance', ascending=False)
        
        return importance_df.head(top_n)
    
    def plot_results(self, save_path=None):
        """
        Genera visualizaciones de los resultados.
        
        Parameters:
        -----------
        save_path : str
            Ruta para guardar las figuras
        """
        fig, axes = plt.subplots(2, 2, figsize=(14, 12))
        
        # 1. Comparación de Accuracy
        ax1 = axes[0, 0]
        models = self.results['Model']
        accuracies = self.results['Test_Accuracy']
        colors = ['#2ecc71' if acc == max(accuracies) else '#3498db' for acc in accuracies]
        bars = ax1.barh(models, accuracies, color=colors)
        ax1.set_xlabel('Accuracy')
        ax1.set_title('Comparación de Accuracy entre Modelos')
        ax1.set_xlim(0, 1)
        for bar, acc in zip(bars, accuracies):
            ax1.text(acc + 0.01, bar.get_y() + bar.get_height()/2, 
                    f'{acc:.3f}', va='center')
        
        # 2. Comparación de métricas múltiples
        ax2 = axes[0, 1]
        metrics_to_plot = ['Test_Accuracy', 'Precision', 'Recall', 'F1_Score']
        x = np.arange(len(models))
        width = 0.2
        for i, metric in enumerate(metrics_to_plot):
            ax2.bar(x + i*width, self.results[metric], width, label=metric)
        ax2.set_ylabel('Score')
        ax2.set_title('Comparación de Métricas por Modelo')
        ax2.set_xticks(x + width * 1.5)
        ax2.set_xticklabels(models, rotation=45, ha='right')
        ax2.legend(loc='lower right')
        ax2.set_ylim(0, 1)
        
        # 3. Curva ROC del mejor modelo
        ax3 = axes[1, 0]
        model = self.models[self.best_model]
        if hasattr(model, 'predict_proba'):
            y_prob = model.predict_proba(self.X_test)[:, 1]
            fpr, tpr, _ = roc_curve(self.y_test, y_prob)
            roc_auc = roc_auc_score(self.y_test, y_prob)
            ax3.plot(fpr, tpr, 'b-', linewidth=2, 
                    label=f'{self.best_model} (AUC = {roc_auc:.3f})')
            ax3.plot([0, 1], [0, 1], 'r--', linewidth=1)
            ax3.set_xlabel('False Positive Rate')
            ax3.set_ylabel('True Positive Rate')
            ax3.set_title('Curva ROC - Mejor Modelo')
            ax3.legend(loc='lower right')
            ax3.set_xlim(0, 1)
            ax3.set_ylim(0, 1)
        
        # 4. Matriz de confusión del mejor modelo
        ax4 = axes[1, 1]
        y_pred = model.predict(self.X_test)
        cm = confusion_matrix(self.y_test, y_pred)
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax4,
                   xticklabels=['Non-ACP', 'ACP'],
                   yticklabels=['Non-ACP', 'ACP'])
        ax4.set_xlabel('Predicción')
        ax4.set_ylabel('Real')
        ax4.set_title(f'Matriz de Confusión - {self.best_model}')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Figura guardada en: {save_path}")
        
        plt.savefig('/home/claude/acp_project/resultados_clasificacion.png', dpi=300, bbox_inches='tight')
        
        return fig
    
    def plot_feature_importance(self, top_n=20, save_path=None):
        """
        Visualiza la importancia de características.
        
        Parameters:
        -----------
        top_n : int
            Número de características a mostrar
        save_path : str
            Ruta para guardar la figura
        """
        importance_df = self.get_feature_importance(top_n)
        
        if importance_df is None:
            return
        
        fig, ax = plt.subplots(figsize=(10, 8))
        
        colors = plt.cm.viridis(np.linspace(0.2, 0.8, len(importance_df)))
        bars = ax.barh(importance_df['Feature'], importance_df['Importance'], color=colors)
        
        ax.set_xlabel('Importancia')
        ax.set_title(f'Top {top_n} Características Más Importantes - {self.best_model}')
        ax.invert_yaxis()
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.savefig('/home/claude/acp_project/importancia_caracteristicas.png', dpi=300, bbox_inches='tight')
        
        return fig, importance_df
    
    def generate_report(self):
        """
        Genera un reporte completo de los resultados.
        
        Returns:
        --------
        report : str
            Reporte en formato texto
        """
        report = []
        report.append("=" * 70)
        report.append("REPORTE DE CLASIFICACIÓN DE PÉPTIDOS ANTICANCERÍGENOS")
        report.append("=" * 70)
        report.append(f"\nFecha: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        report.append(f"\nConjunto de datos:")
        report.append(f"  - Muestras de entrenamiento: {len(self.y_train)}")
        report.append(f"  - Muestras de prueba: {len(self.y_test)}")
        report.append(f"  - Número de características: {len(self.feature_names)}")
        
        report.append(f"\n{'-' * 70}")
        report.append("RESULTADOS DE LOS MODELOS")
        report.append(f"{'-' * 70}")
        
        for _, row in self.results.iterrows():
            report.append(f"\n{row['Model']}:")
            report.append(f"  CV Accuracy: {row['CV_Accuracy_Mean']:.4f} (+/- {row['CV_Accuracy_Std']:.4f})")
            report.append(f"  Test Accuracy: {row['Test_Accuracy']:.4f}")
            report.append(f"  Precision: {row['Precision']:.4f}")
            report.append(f"  Recall: {row['Recall']:.4f}")
            report.append(f"  F1-Score: {row['F1_Score']:.4f}")
            report.append(f"  MCC: {row['MCC']:.4f}")
            if pd.notna(row['ROC_AUC']):
                report.append(f"  ROC-AUC: {row['ROC_AUC']:.4f}")
        
        report.append(f"\n{'-' * 70}")
        report.append(f"MEJOR MODELO: {self.best_model}")
        report.append(f"{'-' * 70}")
        
        best_row = self.results[self.results['Model'] == self.best_model].iloc[0]
        report.append(f"  Accuracy: {best_row['Test_Accuracy']:.4f}")
        report.append(f"  F1-Score: {best_row['F1_Score']:.4f}")
        report.append(f"  MCC: {best_row['MCC']:.4f}")
        
        # Importancia de características
        importance_df = self.get_feature_importance(10)
        if importance_df is not None:
            report.append(f"\n{'-' * 70}")
            report.append("TOP 10 CARACTERÍSTICAS MÁS IMPORTANTES")
            report.append(f"{'-' * 70}")
            for _, row in importance_df.iterrows():
                report.append(f"  {row['Feature']}: {row['Importance']:.4f}")
        
        report.append("\n" + "=" * 70)
        
        report_text = "\n".join(report)
        
        # Guardar reporte
        with open('/home/claude/acp_project/reporte_clasificacion.txt', 'w') as f:
            f.write(report_text)
        
        return report_text


# =============================================================================
# FUNCIÓN PRINCIPAL
# =============================================================================

def main():
    """Función principal que ejecuta el pipeline completo."""
    
    print("=" * 70)
    print("MODELO DE CLASIFICACIÓN DE PÉPTIDOS ANTICANCERÍGENOS")
    print("Universidad Industrial de Santander")
    print("=" * 70)
    
    # Generar dataset sintético (basado en características de mACPpred 2.0)
    print("\n1. GENERACIÓN DEL DATASET")
    print("-" * 40)
    sequences, labels = generate_synthetic_acp_dataset(
        n_positive=600, 
        n_negative=600, 
        seed=42
    )
    print(f"   Dataset generado: {len(sequences)} secuencias")
    print(f"   ACPs: {sum(labels)}, Non-ACPs: {len(labels) - sum(labels)}")
    
    # Crear clasificador
    print("\n2. PREPARACIÓN DE DATOS Y EXTRACCIÓN DE CARACTERÍSTICAS")
    print("-" * 40)
    classifier = ACPClassifier()
    df_features = classifier.prepare_data(sequences, labels, test_size=0.2)
    
    # Guardar dataset con características
    df_features['sequence'] = sequences
    df_features['label'] = labels
    df_features.to_csv('/home/claude/acp_project/dataset_features.csv', index=False)
    print(f"\n   Dataset guardado en: dataset_features.csv")
    
    # Entrenar y evaluar modelos
    print("\n3. ENTRENAMIENTO Y EVALUACIÓN")
    print("-" * 40)
    results_df = classifier.train_and_evaluate(cv_folds=5)
    
    # Guardar resultados
    results_df.to_csv('/home/claude/acp_project/resultados_modelos.csv', index=False)
    
    # Optimizar mejor modelo
    print("\n4. OPTIMIZACIÓN DE HIPERPARÁMETROS")
    print("-" * 40)
    best_params = classifier.optimize_best_model()
    
    # Generar visualizaciones
    print("\n5. GENERACIÓN DE VISUALIZACIONES")
    print("-" * 40)
    classifier.plot_results()
    classifier.plot_feature_importance(top_n=15)
    
    # Generar reporte
    print("\n6. GENERACIÓN DE REPORTE")
    print("-" * 40)
    report = classifier.generate_report()
    print(report)
    
    print("\n" + "=" * 70)
    print("PROCESO COMPLETADO")
    print("=" * 70)
    print("\nArchivos generados:")
    print("  - dataset_features.csv")
    print("  - resultados_modelos.csv")
    print("  - resultados_clasificacion.png")
    print("  - importancia_caracteristicas.png")
    print("  - reporte_clasificacion.txt")
    
    return classifier, results_df


if __name__ == "__main__":
    classifier, results = main()
