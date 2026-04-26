# backend/routes/chat.py
"""
🤖 MICROSERVICE : Chat & LangChain
Module pour répondre à des questions complexes en langage naturel
sur les données clients et prédictions de churn
"""

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from typing import Optional, List
import json

# ============================================
# 1️⃣ INITIALISATION DU ROUTER
# ============================================
router = APIRouter(
    prefix="/chat",
    tags=["🤖 Chat IA & LangChain"],
)

# ============================================
# 2️⃣ MODÈLES DE DONNÉES
# ============================================
class ChatMessage(BaseModel):
    """Message du chat"""
    role: str  # "user" ou "assistant"
    content: str

class ChatRequest(BaseModel):
    """Requête de chat"""
    question: str
    context: Optional[dict] = None  # Contexte optionnel
    conversation_history: Optional[List[ChatMessage]] = None

class ChatResponse(BaseModel):
    """Réponse du chat"""
    success: bool
    question: str
    answer: str
    ai_model: str  # Quel modèle a répondu
    confidence: float  # Confiance dans la réponse (0-1)
    related_clients: Optional[List[dict]] = None
    data_summary: Optional[dict] = None
    followup_suggestions: List[str]  # Suggestions de questions suivantes

# ============================================
# 3️⃣ VARIABLES GLOBALES
# ============================================
customers_data = None

# ============================================
# 4️⃣ FONCTION D'INITIALISATION
# ============================================
def init_chat_service(customers: List[dict]):
    """
    Initialiser le service de chat
    À appeler au démarrage
    """
    global customers_data
    customers_data = customers
    print(f"✅ Service Chat initialisé avec {len(customers)} clients")

# ============================================
# 5️⃣ FONCTIONS UTILITAIRES INTERNES
# ============================================

def analyze_question(question: str) -> dict:
    """
    Analyser une question pour extraire l'intention
    
    Retourne:
    {
        "type": "region|risk|loyalty|comparison|stats|general",
        "keywords": [...],
        "entities": {...}
    }
    """
    
    question_lower = question.lower()
    
    # Mots-clés par type de question
    region_keywords = ["région", "region", "nord", "sud", "est", "ouest", "centre", "lyon", "marseille", "paris"]
    risk_keywords = ["risque", "risk", "danger", "churn", "partir", "quitter", "départ", "attrition"]
    loyalty_keywords = ["loyal", "fidèle", "fidélité", "ancien", "longtemps", "tenure", "ancienneté"]
    comparison_keywords = ["comparer", "versus", "vs", "différence", "rapport", "comparaison"]
    stats_keywords = ["moyenne", "total", "somme", "nombre", "combien", "statistiques", "stats", "percent", "%"]
    
    detected_type = "general"
    detected_keywords = []
    
    # Détecter le type
    if any(k in question_lower for k in region_keywords):
        detected_type = "region"
        detected_keywords = [k for k in region_keywords if k in question_lower]
    elif any(k in question_lower for k in risk_keywords):
        detected_type = "risk"
        detected_keywords = [k for k in risk_keywords if k in question_lower]
    elif any(k in question_lower for k in loyalty_keywords):
        detected_type = "loyalty"
        detected_keywords = [k for k in loyalty_keywords if k in question_lower]
    elif any(k in question_lower for k in comparison_keywords):
        detected_type = "comparison"
        detected_keywords = [k for k in comparison_keywords if k in question_lower]
    elif any(k in question_lower for k in stats_keywords):
        detected_type = "stats"
        detected_keywords = [k for k in stats_keywords if k in question_lower]
    
    return {
        "type": detected_type,
        "keywords": detected_keywords,
        "original_question": question
    }

def extract_region(question: str) -> Optional[str]:
    """Extraire le nom de la région d'une question"""
    regions = {
        "nord": "Nord",
        "sud": "Sud",
        "est": "Est",
        "ouest": "Ouest",
        "centre": "Centre"
    }
    
    question_lower = question.lower()
    for key, value in regions.items():
        if key in question_lower:
            return value
    
    return None

def get_clients_by_region(region: str) -> List[dict]:
    """Récupérer tous les clients d'une région"""
    if not customers_data:
        return []
    
    return [c for c in customers_data if c.get("region") == region]

def get_clients_by_risk(min_prob: float, max_prob: float = 1.0) -> List[dict]:
    """Récupérer les clients avec probabilité de churn dans une plage"""
    if not customers_data:
        return []
    
    return [c for c in customers_data 
            if min_prob <= c.get("churn_probability", 0) <= max_prob]

def calculate_region_stats(region: str) -> dict:
    """Calculer statistiques pour une région"""
    clients = get_clients_by_region(region)
    
    if not clients:
        return {}
    
    total = len(clients)
    at_risk = sum(1 for c in clients if c.get("churn_probability", 0) > 0.7)
    avg_charges = sum(c.get("monthly_charges", 0) for c in clients) / total
    avg_tenure = sum(c.get("tenure_months", 0) for c in clients) / total
    
    return {
        "region": region,
        "total_clients": total,
        "at_risk_count": at_risk,
        "at_risk_percentage": round((at_risk / total) * 100, 2),
        "avg_monthly_charges": round(avg_charges, 2),
        "avg_tenure_months": round(avg_tenure, 1)
    }

# ============================================
# 6️⃣ GÉNÉRATEURS DE RÉPONSES IA INTELLIGENTES
# ============================================

def response_about_region(question: str, analysis: dict) -> ChatResponse:
    """Répondre à une question sur une région"""
    
    region = extract_region(question)
    if not region:
        return ChatResponse(
            success=False,
            question=question,
            answer="Je n'ai pas pu identifier la région demandée. Veuillez mentionner: Nord, Sud, Est, Ouest ou Centre.",
            ai_model="pattern_matcher",
            confidence=0.3,
            followup_suggestions=[
                "Parlez-moi des clients en région Nord",
                "Quel est le taux de churn en région Sud?",
                "Quels clients sont à risque en région Est?"
            ]
        )
    
    stats = calculate_region_stats(region)
    clients_at_risk = get_clients_by_region(region)
    clients_at_risk = [c for c in clients_at_risk if c.get("churn_probability", 0) > 0.7]
    
    answer = f"""
📍 **Analyse Région {region}:**

- **Total de clients:** {stats.get('total_clients', 0)}
- **Clients à risque élevé:** {stats.get('at_risk_count', 0)} ({stats.get('at_risk_percentage', 0)}%)
- **Charges mensuelles moyennes:** {stats.get('avg_monthly_charges', 0)}€
- **Ancienneté moyenne:** {stats.get('avg_tenure_months', 0)} mois

🚨 **Top 3 clients à surveiller en {region}:**
"""
    
    for i, client in enumerate(clients_at_risk[:3], 1):
        answer += f"\n{i}. {client.get('name')} - Risque: {client.get('churn_probability', 0):.0%}"
    
    return ChatResponse(
        success=True,
        question=question,
        answer=answer,
        ai_model="regional_analyzer",
        confidence=0.95,
        related_clients=clients_at_risk[:5],
        data_summary=stats,
        followup_suggestions=[
            f"Quels services offrir pour retenir ces clients?",
            f"Quel est le CLV (client lifetime value) des clients à risque?",
            f"Comparer la région {region} avec une autre région"
        ]
    )

def response_about_risk(question: str, analysis: dict) -> ChatResponse:
    """Répondre à une question sur les clients à risque"""
    
    at_risk = get_clients_by_risk(0.7)
    high_risk = get_clients_by_risk(0.8)
    
    answer = f"""
🚨 **Analyse des Risques de Churn:**

**Vue d'ensemble:**
- Clients à risque ÉLEVÉ (>70%): {len(at_risk)}
- Clients CRITIQUES (>80%): {len(high_risk)}

**Top 5 clients les plus menacés:**
"""
    
    sorted_at_risk = sorted(at_risk, key=lambda x: x.get("churn_probability", 0), reverse=True)
    
    for i, client in enumerate(sorted_at_risk[:5], 1):
        prob = client.get('churn_probability', 0)
        region = client.get('region', 'Unknown')
        answer += f"\n{i}. **{client.get('name')}** - {prob:.0%} [Région: {region}]"
    
    answer += """
    
💡 **Actions recommandées:**
- Contacter les clients critiques (>80%)
- Proposer des offres de rétention
- Analyser les raisons du désabonnement
"""
    
    return ChatResponse(
        success=True,
        question=question,
        answer=answer,
        ai_model="risk_analyzer",
        confidence=0.92,
        related_clients=sorted_at_risk[:10],
        data_summary={
            "total_at_risk": len(at_risk),
            "critical_count": len(high_risk)
        },
        followup_suggestions=[
            "Quels sont les facteurs principaux de churn?",
            "Quel segment risque le plus?",
            "Coûts d'acquisition vs retention?"
        ]
    )

def response_about_loyalty(question: str, analysis: dict) -> ChatResponse:
    """Répondre à une question sur la fidélité"""
    
    loyal_clients = get_clients_by_risk(0.0, 0.3)  # Faible risque = loyauté
    
    avg_tenure = sum(c.get("tenure_months", 0) for c in loyal_clients) / len(loyal_clients) if loyal_clients else 0
    
    answer = f"""
✅ **Analyse de Fidélité Client:**

**Clients fidèles (risque <30%): {len(loyal_clients)}**

- Ancienneté moyenne: {avg_tenure:.1f} mois
- Représentent: {len(loyal_clients)}/{len(customers_data)} clients ({len(loyal_clients)/len(customers_data)*100:.1f}%)

**Top 5 clients les plus loyaux:**
"""
    
    sorted_loyal = sorted(loyal_clients, key=lambda x: x.get("tenure_months", 0), reverse=True)
    
    for i, client in enumerate(sorted_loyal[:5], 1):
        tenure = client.get('tenure_months', 0)
        answer += f"\n{i}. {client.get('name')} - {tenure} mois d'ancienneté"
    
    return ChatResponse(
        success=True,
        question=question,
        answer=answer,
        ai_model="loyalty_analyzer",
        confidence=0.90,
        related_clients=sorted_loyal[:10],
        data_summary={
            "loyal_clients": len(loyal_clients),
            "avg_tenure": round(avg_tenure, 2)
        },
        followup_suggestions=[
            "Comment augmenter la fidélité?",
            "Programmes de rewards pour loyaux clients?",
            "Upsell opportunities?"
        ]
    )

def response_stats(question: str, analysis: dict) -> ChatResponse:
    """Répondre à une question statistique"""
    
    total = len(customers_data)
    at_risk = len(get_clients_by_risk(0.7))
    avg_charges = sum(c.get("monthly_charges", 0) for c in customers_data) / total
    total_revenue = sum(c.get("total_charges", 0) for c in customers_data)
    
    answer = f"""
📊 **Statistiques Globales:**

- **Clients totaux:** {total}
- **Clients à risque:** {at_risk} ({at_risk/total*100:.1f}%)
- **Revenus totaux:** {total_revenue:,.0f}€
- **Revenu moyen par client:** {avg_charges:.2f}€/mois

Par région:
"""
    
    regions = ["Nord", "Sud", "Est", "Ouest", "Centre"]
    for region in regions:
        clients_region = get_clients_by_region(region)
        count = len(clients_region)
        answer += f"\n- **{region}:** {count} clients"
    
    return ChatResponse(
        success=True,
        question=question,
        answer=answer,
        ai_model="stats_analyzer",
        confidence=0.98,
        data_summary={
            "total_clients": total,
            "at_risk": at_risk,
            "total_revenue": total_revenue,
            "avg_monthly_charges": avg_charges
        },
        followup_suggestions=[
            "Détails par région?",
            "Tendances temporelles?",
            "Prédictions futures?"
        ]
    )

# ============================================
# 7️⃣ ROUTEUR PRINCIPAL
# ============================================

@router.post("/ask", response_model=ChatResponse, summary="Poser une question IA")
async def ask_ai(request: ChatRequest) -> ChatResponse:
    """
    🤖 Poser une question complexe sur les données de churn
    
    **Exemples de questions:**
    - "Quels clients risquent de partir en région Nord?"
    - "Donne-moi les 5 clients les plus à risque"
    - "Combien de clients sont fidèles?"
    - "Quel est le revenu total par région?"
    - "Compare le churn Nord vs Sud"
    
    **Le système comprend:**
    - Questions par région
    - Questions sur les risques
    - Questions sur la fidélité
    - Questions statistiques
    
    **Réponse inclut:**
    - Réponse textuelle
    - Liste de clients pertinents
    - Résumé des données
    - Suggestions de questions suivantes
    """
    
    try:
        # ✅ Étape 1: Analyser la question
        analysis = analyze_question(request.question)
        print(f"📝 Analyse: {analysis['type']}")
        
        # ✅ Étape 2: Router vers le bon générateur de réponse
        if analysis["type"] == "region":
            return response_about_region(request.question, analysis)
        
        elif analysis["type"] == "risk":
            return response_about_risk(request.question, analysis)
        
        elif analysis["type"] == "loyalty":
            return response_about_loyalty(request.question, analysis)
        
        elif analysis["type"] == "stats":
            return response_stats(request.question, analysis)
        
        else:
            # Réponse générique
            return ChatResponse(
                success=True,
                question=request.question,
                answer="""Je suis votre assistant BI spécialisé dans l'analyse de churn client.
                
Je peux vous aider avec:
- **Questions régionales:** "Clients en région Nord?"
- **Risques:** "Quels clients à risque?"
- **Fidélité:** "Clients loyaux?"
- **Statistiques:** "Total revenus?"

Comment puis-je vous aider?""",
                ai_model="general_chatbot",
                confidence=0.5,
                followup_suggestions=[
                    "Parlez-moi des clients à risque en région Nord",
                    "Quels sont mes clients les plus loyaux?",
                    "Statistiques par région?"
                ]
            )
        
    except Exception as e:
        print(f"❌ Erreur chat: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Erreur: {str(e)}")

@router.get("/health", summary="Santé du service Chat")
async def health_check():
    """Vérifier que le service de chat est opérationnel"""
    return {
        "status": "🟢 Service actif",
        "customers_loaded": customers_data is not None,
        "service": "chat"
    }

# ============================================
# 8️⃣ ROUTE DE TEST
# ============================================
@router.get("/suggestions", summary="Suggestions de questions")
async def get_suggestions():
    """Récupérer des suggestions de questions à poser"""
    return {
        "suggestions": [
            "Quels clients risquent de partir?",
            "Parlez-moi de la région Nord",
            "Quels clients sont les plus loyaux?",
            "Combien de clients à risque critique?",
            "Quel est le revenu total par région?",
            "Comparez le taux de churn Nord vs Sud",
            "Top 10 clients en danger?",
            "Clients avec plus de 24 mois d'ancienneté?"
        ]
    }
