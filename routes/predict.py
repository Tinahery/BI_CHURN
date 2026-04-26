# backend/routes/predict.py
"""
🎯 MICROSERVICE : Prédictions Churn
Ce module gère UNIQUEMENT la prédiction de churn
Peut être testé indépendamment
"""

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
import pickle
import json
from typing import Optional, List
import pandas as pd

# ============================================
# 1️⃣ INITIALISATION DU ROUTER
# ============================================
router = APIRouter(
    prefix="/predict",
    tags=["🎯 Prédictions Churn"],
    responses={404: {"description": "Non trouvé"}}
)

# ============================================
# 2️⃣ MODÈLES DE DONNÉES (Pydantic)
# ============================================
class ClientRequest(BaseModel):
    """Requête de prédiction"""
    client_id: str
    features: Optional[dict] = None  # Features optionnels

class ChurnPredictionResponse(BaseModel):
    """Réponse de prédiction"""
    success: bool
    client_id: str
    probability: float
    risk_level: str
    risk_color: str
    confidence: float
    explanation: str

# ============================================
# 3️⃣ VARIABLES GLOBALES
# ============================================
model = None
scaler = None
feature_names = None

# ============================================
# 4️⃣ FONCTION D'INITIALISATION
# ============================================
def init_predict_service(model_path: str, customers_data: List[dict]):
    """
    Initialiser le service de prédiction
    À appeler au démarrage du server dans main.py
    """
    global model, feature_names
    
    try:
        with open(model_path, 'rb') as f:
            model = pickle.load(f)
        print(f"✅ Modèle chargé: {model_path}")
        
        # Supposant que le modèle a ces features
        feature_names = [
            'tenure_months',
            'monthly_charges',
            'total_charges',
            'has_contract'
        ]
        
    except FileNotFoundError:
        print(f"❌ Modèle non trouvé: {model_path}")
        model = None

# ============================================
# 5️⃣ FONCTIONS UTILITAIRES INTERNES
# ============================================

def get_client_features(client_id: str, customers_data: List[dict]) -> dict:
    """Récupérer les features d'un client"""
    for client in customers_data:
        if client.get("id") == client_id:
            return {
                "tenure_months": client.get("tenure_months", 0),
                "monthly_charges": client.get("monthly_charges", 0),
                "total_charges": client.get("total_charges", 0),
                "has_contract": 1 if client.get("has_contract") else 0,
            }
    return None

def get_client_info(client_id: str, customers_data: List[dict]) -> dict:
    """Récupérer les informations complètes d'un client"""
    for client in customers_data:
        if client.get("id") == client_id:
            return client
    return None

def probability_to_risk_level(prob: float) -> tuple:
    """Convertir probabilité en niveau de risque"""
    if prob >= 0.8:
        return ("CRITIQUE", "🔴", "Client très susceptible de partir")
    elif prob >= 0.6:
        return ("ÉLEVÉ", "🟠", "Client à surveiller attentivement")
    elif prob >= 0.4:
        return ("MOYEN", "🟡", "Client avec risque modéré")
    else:
        return ("FAIBLE", "🟢", "Client loyal")

def create_explanation(probability: float, client_info: dict) -> str:
    """Créer une explication lisible de la prédiction"""
    risk_level, _, desc = probability_to_risk_level(probability)
    
    explanation = f"{desc}. "
    
    # Ajouter contexte basé sur les données du client
    if client_info:
        tenure = client_info.get("tenure_months", 0)
        charges = client_info.get("monthly_charges", 0)
        
        if tenure < 12:
            explanation += "⚠️ Client nouveau (moins de 12 mois). "
        elif tenure > 36:
            explanation += "✅ Client ancien (fidélité potentielle). "
        
        if charges > 100:
            explanation += "💰 Coûts mensuels élevés. "
    
    return explanation

# ============================================
# 6️⃣ ROUTES DE L'API
# ============================================

@router.post(
    "/single",
    response_model=ChurnPredictionResponse,
    summary="Prédire churn pour un client"
)
async def predict_single_churn(
    request: ClientRequest,
    customers_data: List[dict] = None
) -> ChurnPredictionResponse:
    """
    📍 Prédire le risque de churn pour UN client
    
    **Paramètres:**
    - client_id: ID du client (ex: "C001")
    - features: Features optionnels (sinon récupérés depuis données)
    
    **Exemple requête:**
    ```json
    {
        "client_id": "C001",
        "features": {
            "tenure_months": 24,
            "monthly_charges": 65.50,
            "total_charges": 1572.00,
            "has_contract": 1
        }
    }
    ```
    
    **Exemple réponse:**
    ```json
    {
        "success": true,
        "client_id": "C001",
        "probability": 0.15,
        "risk_level": "FAIBLE",
        "risk_color": "🟢",
        "confidence": 0.95,
        "explanation": "Client loyal..."
    }
    ```
    """
    
    try:
        # ✅ Étape 1: Récupérer les features
        if request.features:
            features = request.features
        else:
            if not customers_data:
                raise HTTPException(status_code=400, detail="Données clients non chargées")
            
            features = get_client_features(request.client_id, customers_data)
            if not features:
                raise HTTPException(status_code=404, detail=f"Client {request.client_id} non trouvé")
        
        # ✅ Étape 2: Construire le vecteur de features
        feature_vector = [
            features.get("tenure_months", 0),
            features.get("monthly_charges", 0),
            features.get("total_charges", 0),
            features.get("has_contract", 0),
        ]
        
        # ✅ Étape 3: Faire la prédiction
        if model is None:
            probability = 0.5  # Valeur par défaut
            confidence = 0.0
        else:
            # Prédiction avec probabilité
            probability = model.predict_proba([feature_vector])[0][1]
            confidence = max(model.predict_proba([feature_vector])[0]) * 100
        
        # ✅ Étape 4: Déterminer le niveau de risque
        risk_level, risk_color, _ = probability_to_risk_level(probability)
        
        # ✅ Étape 5: Créer explication
        client_info = get_client_info(request.client_id, customers_data) if customers_data else None
        explanation = create_explanation(probability, client_info)
        
        return ChurnPredictionResponse(
            success=True,
            client_id=request.client_id,
            probability=round(probability, 4),
            risk_level=risk_level,
            risk_color=risk_color,
            confidence=round(confidence, 2),
            explanation=explanation
        )
        
    except HTTPException as e:
        raise e
    except Exception as e:
        print(f"❌ Erreur dans predict_single_churn: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Erreur serveur: {str(e)}")

@router.post(
    "/batch",
    summary="Prédire churn pour plusieurs clients",
    tags=["Batch"]
)
async def predict_batch_churn(
    client_ids: List[str],
    customers_data: List[dict] = None
):
    """
    📊 Prédire le risque de churn pour PLUSIEURS clients
    Utile pour générer des rapports
    
    **Paramètres:**
    - client_ids: Liste des IDs clients
    
    **Exemple:**
    ```json
    {
        "client_ids": ["C001", "C002", "C003"]
    }
    ```
    """
    
    predictions = []
    
    for client_id in client_ids:
        try:
            # Réutiliser la fonction single
            request = ClientRequest(client_id=client_id)
            prediction = await predict_single_churn(request, customers_data)
            predictions.append(prediction)
        except Exception as e:
            print(f"⚠️ Erreur pour {client_id}: {str(e)}")
            continue
    
    return {
        "success": True,
        "total": len(client_ids),
        "processed": len(predictions),
        "predictions": predictions,
        "at_risk": sum(1 for p in predictions if p.risk_level in ["CRITIQUE", "ÉLEVÉ"])
    }

@router.get("/by-region/{region}", summary="Prédictions par région")
async def predict_by_region(region: str, customers_data: List[dict] = None):
    """
    🗺️ Prédire churn pour tous les clients d'une région
    
    **Régions disponibles:**
    - Nord
    - Sud
    - Est
    - Ouest
    - Centre
    """
    
    if not customers_data:
        raise HTTPException(status_code=400, detail="Données clients non chargées")
    
    # Filtrer par région
    clients_in_region = [c for c in customers_data if c.get("region") == region]
    
    if not clients_in_region:
        raise HTTPException(status_code=404, detail=f"Aucun client en {region}")
    
    # Faire prédictions
    predictions = []
    for client in clients_in_region:
        try:
            request = ClientRequest(client_id=client["id"])
            prediction = await predict_single_churn(request, customers_data)
            predictions.append(prediction.dict())
        except:
            continue
    
    # Statistiques
    total = len(predictions)
    at_risk = sum(1 for p in predictions if p.get("risk_level") in ["CRITIQUE", "ÉLEVÉ"])
    avg_probability = sum(p.get("probability", 0) for p in predictions) / total if total > 0 else 0
    
    return {
        "region": region,
        "total_clients": total,
        "at_risk_count": at_risk,
        "at_risk_percentage": round((at_risk / total) * 100, 2) if total > 0 else 0,
        "avg_churn_probability": round(avg_probability, 4),
        "predictions": predictions
    }

@router.get("/top-at-risk", summary="Top 10 clients à risque")
async def get_top_at_risk(customers_data: List[dict] = None):
    """
    🚨 Récupérer les 10 clients avec le risque de churn le plus élevé
    """
    
    if not customers_data:
        raise HTTPException(status_code=400, detail="Données clients non chargées")
    
    predictions = []
    
    for client in customers_data:
        try:
            request = ClientRequest(client_id=client["id"])
            prediction = await predict_single_churn(request, customers_data)
            predictions.append(prediction.dict())
        except:
            continue
    
    # Trier par probabilité décroissante
    predictions_sorted = sorted(
        predictions,
        key=lambda x: x.get("probability", 0),
        reverse=True
    )
    
    return {
        "total_clients": len(customers_data),
        "top_10_at_risk": predictions_sorted[:10]
    }

# ============================================
# 7️⃣ HEALTH CHECK
# ============================================
@router.get("/health", summary="Santé du service")
async def health_check():
    """Vérifier que le service de prédiction est opérationnel"""
    return {
        "status": "🟢 Service actif",
        "model_loaded": model is not None,
        "service": "predict"
    }
