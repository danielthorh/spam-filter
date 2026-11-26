# Filtro de spam: Naive Bayes vs Gradient Boosting (Spambase)

Comparación de variantes de Naive Bayes y Gradient Boosting sobre el dataset
[Spambase de UCI](https://archive.ics.uci.edu/dataset/94/spambase) (4601 correos, 57 features numéricas).

El criterio de evaluación es el de un filtro de spam real: **mandar un correo legítimo a spam es más caro que
dejar pasar un spam**. Por eso los modelos se comparan por el **spam detectado con una tasa de falsos positivos ≤ 1%**,
no por accuracy ni AUC.

## Resultados (test)

| Modelo | AUC | Spam detectado (FPR ≤ 1%) | Spam que se cuela |
|---|---|---|---|
| **Gradient Boosting** | **0.993** | **79.7%** | **68** |
| Bernoulli NB | 0.961 | 57.6% | 142 |
| NB mixto (Bernoulli + Gaussian) | 0.956 | 57.6% | 142 |
| Multinomial / Complement NB | 0.968 | 44.2% | 187 |
| Gaussian NB (log1p) | 0.965 | 41.2% | 197 |
| Gaussian NB (crudo) | 0.955 | 30.5% | 233 |

Hallazgos principales:
- Elegir por AUC lleva al modelo equivocado: Multinomial gana en AUC, pero Bernoulli detecta mucho más spam con FPR baja.
- Complement NB no aporta nada frente a Multinomial en un problema binario con desbalance leve.
- Gradient Boosting deja pasar menos de la mitad de spam que el mejor Naive Bayes.
- La mayoría de los spams que se cuelan son spams "sobrios" (pocas señales, pocas mayúsculas, cortos). El límite
  está en las 57 features del dataset, no en el algoritmo.

## Contenido del notebook

1. Exploración y limpieza (391 duplicados y 6 filas con etiqueta contradictoria eliminadas)
2. Seis variantes de Naive Bayes con pipelines sin fuga de datos
3. Validación cruzada y ajuste de hiperparámetros
4. Ajuste del umbral para FPR ≤ 1% con predicciones *out-of-fold*
5. Interpretación de features
6. Gradient Boosting y comparación
7. Análisis de los errores
8. Naive Bayes implementado desde cero en numpy y comparado con sklearn

## Cómo ejecutarlo

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook spam_naive_bayes.ipynb
```

El dataset se descarga automáticamente con `ucimlrepo` (necesita conexión a internet).

## Limitaciones

- Spambase no contiene el texto de los correos: el modelo no clasifica correos nuevos sin un extractor que
  reproduzca las 57 features.
- Las palabras más indicativas de correo legítimo (`george`, `hp`, `650`) son propias del buzón del donante del
  dataset y no generalizan a otros buzones.
- El test tiene 506 correos legítimos, así que las tasas de falsos positivos en torno al 1% son ruidosas.
