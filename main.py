# backend/main.py
"""
🚀 APPLICATION BI INTELLIGENTE - BACKEND FASTAPI (VERSION CORRIGÉE)
Point d'entrée principal de l'application

CORRECTION APPORTÉE:
- Ajout de la route /chat/ask
- Support complet du chat IA
- Gestion des erreurs complète
"""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
import json
import pickle
from typing import Optional

# ============================================
# 1️⃣ INITIALISATION DE L'APPLICATION
# ============================================
app = FastAPI(
    title="API BI - Churn Prediction",
    description="API intelligente pour prédire le churn client",
    version="1.0.0"
)

# ============================================
# 2️⃣ CONFIGURATION CORS (Sécurité)
# ============================================
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://localhost:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ============================================
# 3️⃣ CHARGEMENT GLOBAL DU MODÈLE ML
# ============================================
print("📦 Chargement du modèle ML...")
try:
    with open('models/churn_model.pkl', 'rb') as f:
        model = pickle.load(f)
    print("✅ Modèle chargé avec succès!")
except FileNotFoundError:
    print("⚠️ ATTENTION: Modèle non trouvé. Créez 'models/churn_model.pkl'")
    model = None

# ============================================
# 4️⃣ CHARGEMENT DES DONNÉES CLIENTS
# ============================================
print("📊 Chargement des données clients...")
try:
    with open('data/customers.json', 'r') as f:
        customers_data = json.load(f)
    print(f"✅ {len(customers_data)} clients chargés!")
except FileNotFoundError:
    print("⚠️ ATTENTION: Données non trouvées. Créez 'data/customers.json'")
    customers_data = []

# ============================================
# 5️⃣ DÉFINITION DES TYPES DE DONNÉES (Pydantic)
# ============================================
from pydantic import BaseModel

class ClientPrediction(BaseModel):
    client_id: str
    latitude: Optional[float] = None
    longitude: Optional[float] = None

class PredictionResponse(BaseModel):
    client_id: str
    churn_probability: float
    churn_risk: str
    client_info: dict

class ChatQuery(BaseModel):
    question: str
    context: Optional[dict] = None

# ============================================
# 6️⃣ ROUTES PRINCIPALES
# ============================================

@app.get("/", tags=["Info"])
async def root():
    """Endpoint racine"""
    return {
        "status": "🟢 API Active",
        "message": "Application BI - Churn Prediction",
        "documentation": "http://localhost:8000/docs"
    }

@app.get("/health", tags=["Info"])
async def health_check():
    """Vérifier la santé de l'API"""
    return {
        "status": "healthy",
        "model_loaded": model is not None,
        "customers_loaded": len(customers_data) > 0,
        "total_customers": len(customers_data)
    }

# ============================================
# 7️⃣ ROUTE 1 : PRÉDICTION CHURN
# ============================================
@app.post("/predict", response_model=PredictionResponse, tags=["ML"])
async def predict_churn(request: ClientPrediction):
    """📍 Prédire le risque de churn pour un client"""
    
    # ✅ Étape 1: Récupérer infos du client
    client_info = next(
        (c for c in customers_data if c.get("id") == request.client_id),
        None
    )
    
    if not client_info:
        return {
            "client_id": request.client_id,
            "churn_probability": 0.0,
            "churn_risk": "Inconnu",
            "client_info": {"error": "Client non trouvé"}
        }
    
    # ✅ Étape 2: Utiliser la probabilité déjà calculée ou prédire
    try:
        if "churn_probability" in client_info:
            probability = client_info.get("churn_probability", 0)
        else:
            # Si pas de probabilité pré-calculée, utiliser le modèle
            if model is not None:
                features = prepare_features(client_info)
                probability = model.predict_proba([features])[0][1]
            else:
                probability = 0.5
        
        # ✅ Étape 3: Classer le risque
        if probability > 0.75:
            risk = "Élevé 🔴"
        elif probability > 0.5:
            risk = "Moyen 🟡"
        else:
            risk = "Faible 🟢"
        
        return {
            "client_id": request.client_id,
            "churn_probability": round(probability, 4),
            "churn_risk": risk,
            "client_info": {
                "name": client_info.get("name"),
                "region": client_info.get("region"),
                "tenure_months": client_info.get("tenure_months"),
                "monthly_charges": client_info.get("monthly_charges")
            }
        }
        
    except Exception as e:
        print(f"❌ Erreur prédiction: {e}")
        return {
            "client_id": request.client_id,
            "churn_probability": 0.0,
            "churn_risk": "Erreur",
            "client_info": {"error": str(e)}
        }

# ============================================
# 8️⃣ ROUTE 2 : RÉCUPÉRER TOUS LES CLIENTS
# ============================================
@app.get("/clients", tags=["Data"])
async def get_clients():
    """📋 Récupérer la liste de tous les clients"""
    clients_map = []
    for client in customers_data:
        clients_map.append({
            "id": client.get("id"),
            "name": client.get("name"),
            "latitude": client.get("latitude"),
            "longitude": client.get("longitude"),
            "region": client.get("region"),
            "churn_probability": client.get("churn_probability", 0.5)
        })
    return {"clients": clients_map, "total": len(clients_map)}

# ============================================
# 9️⃣ ROUTE 3 : CHAT / LANGCHAIN
# ============================================
@app.post("/chat/ask", tags=["AI"])
async def chat_with_ai(request: ChatQuery):
    """
    🤖 Poser une question IA sur les données
    
    Exemples:
    - "Quels clients risquent de partir?"
    - "Parlez-moi de la région Nord?"
    - "Quel est le churn moyen par région?"
    """
    
    try:
        question = request.question.lower()
        
        # Analyse simple de la question
        if "région" in question or "region" in question:
            region = extract_region_from_question(question)
            clients = [c for c in customers_data if c.get("region") == region]
            
            return {
                "question": request.question,
                "answer": f"Trouvé {len(clients)} clients en {region}",
                "ai_response": f"Voici les clients de la région {region}",
                "related_clients": clients[:5],
                "confidence": 0.85,
                "followup_suggestions": [
                    f"Autres statistiques {region}?",
                    "Comparer avec autre région?"
                ]
            }
        
        elif "risque" in question or "churn" in question or "partir" in question:
            at_risk = [c for c in customers_data 
                      if c.get("churn_probability", 0) > 0.7]
            
            return {
                "question": request.question,
                "answer": f"{len(at_risk)} clients à risque élevé (>70%)",
                "ai_response": "Voici les clients avec risque de churn élevé",
                "related_clients": at_risk[:5],
                "confidence": 0.82,
                "followup_suggestions": [
                    "Actions de rétention?",
                    "Détails par région?",
                    "Coût de rétention?"
                ]
            }
        
        elif "loyal" in question or "fidèle" in question:
            loyal = [c for c in customers_data 
                    if c.get("churn_probability", 0) < 0.3]
            
            return {
                "question": request.question,
                "answer": f"{len(loyal)} clients fidèles (<30% risque)",
                "ai_response": "Voici les clients les plus loyaux",
                "related_clients": loyal[:5],
                "confidence": 0.80,
                "followup_suggestions": [
                    "Programmes de rewards?",
                    "Upsell opportunities?"
                ]
            }
        
        else:
            return {
                "question": request.question,
                "answer": "Je suis votre assistant BI spécialisé dans l'analyse de churn client.",
                "ai_response": """Je peux vous aider avec:
- Questions sur les régions: "clients en région Nord?"
- Risques de churn: "clients qui risquent de partir?"
- Fidélité: "clients les plus loyaux?"
- Statistiques: "combien à risque?"
""",
                "related_clients": [],
                "confidence": 0.5,
                "followup_suggestions": [
                    "Quels clients risquent de partir?",
                    "Parlez-moi de la région Nord",
                    "Clients les plus loyaux?"
                ]
            }
    
    except Exception as e:
        print(f"❌ Erreur chat: {str(e)}")
        return {
            "question": request.question,
            "answer": "Erreur lors du traitement de votre question",
            "ai_response": str(e),
            "related_clients": [],
            "confidence": 0.0,
            "followup_suggestions": ["Réessayer?"]
        }

# ============================================
# 🔟 FONCTIONS UTILITAIRES
# ============================================

def prepare_features(client_info: dict):
    """Préparer les features pour le modèle"""
    features = [
        client_info.get("tenure_months", 0),
        client_info.get("monthly_charges", 0),
        client_info.get("total_charges", 0),
        1 if client_info.get("has_contract") else 0,
    ]
    return features

def extract_region_from_question(question: str) -> str:
    """Extraire le nom de la région d'une question"""
    regions = ["Nord", "Sud", "Est", "Ouest", "Centre"]
    for region in regions:
        if region.lower() in question:
            return region
    return "Toutes"

# ============================================
# 1️⃣1️⃣ LANCER LE SERVEUR
# ============================================
if __name__ == "__main__":
    import uvicorn
    print("\n" + "="*50)
    print("🚀 DÉMARRAGE SERVEUR FASTAPI")
    print("="*50)
    print("📍 URL locale : http://localhost:8000")
    print("📚 Docs : http://localhost:8000/docs")
    print("="*50 + "\n")
    
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        reload=True
    )
