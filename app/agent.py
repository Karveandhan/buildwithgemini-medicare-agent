import base64
import os
import sqlite3
import uuid
from google import genai
from google.adk.agents import Agent
from google.adk.agents.callback_context import CallbackContext
from google.adk.apps import App
from google.adk.code_executors import AgentEngineSandboxCodeExecutor
from google.adk.models import Gemini
from google.adk.tools import ToolContext
from google.adk.tools.preload_memory_tool import PreloadMemoryTool
from google.cloud import firestore, storage
from google.genai import types

from app.a2ui_utils import a2ui_callback

# Robust database path resolution
_POSSIBLE_DB_PATHS = [
    os.path.join(os.path.dirname(__file__), "medicare_database.db"),
    "/config/Desktop/BuildWithGemini/medicare_docs/medicare_database.db",
    "/config/Desktop/BuildWithGemini/medicare-agent/app/medicare_database.db",
]
DB_PATH = next((p for p in _POSSIBLE_DB_PATHS if os.path.exists(p)), _POSSIBLE_DB_PATHS[0])
PROJECT_ID = "qwiklabs-gcp-03-d5d949e269a4"
LOCATION = "us-east1"
MODEL = "gemini-2.5-flash"
MEMORY_BANK_ID = "8871323257047875584"
MEMORY_BANK_LOCATION = "us-central1"

# Deployed Agent Engine resource name
AGENT_ENGINE_RESOURCE_NAME = "projects/517589332519/locations/us-east1/reasoningEngines/5095207251858161664"

# CRITICAL: Hardcode GCP Project ID as explicit string for Firestore client & Agent Platform
FIRESTORE_PROJECT_ID = "qwiklabs-gcp-03-d5d949e269a4"
FIRESTORE_COLLECTION = "saved_medicare_plans"

# CRITICAL: Hardcode Public Cloud Storage bucket name for domain image publishing
PUBLIC_GCS_BUCKET = "qwiklabs-gcp-03-d5d949e269a4-medicare-rag"

# Point ADK Memory Service to Vertex AI Memory Bank instance
os.environ["MEMORY_SERVICE_URI"] = f"agentengine://{MEMORY_BANK_ID}"
os.environ["GOOGLE_CLOUD_PROJECT"] = PROJECT_ID

# Secure Agent Platform code execution sandbox
code_executor = AgentEngineSandboxCodeExecutor(
    agent_engine_resource_name=AGENT_ENGINE_RESOURCE_NAME
)

_INSTRUCTION_FILE = os.path.join(os.path.dirname(__file__), "a2ui_instruction.txt")
if os.path.exists(_INSTRUCTION_FILE):
    with open(_INSTRUCTION_FILE, "r") as f:
        a2ui_instruction = f.read()
else:
    a2ui_instruction = (
        "You are Medicare Navigator AI, an expert assistant guiding beneficiaries and caregivers through Medicare options."
    )


async def generate_memories_callback(callback_context: CallbackContext):
    """WRITE: After each turn, extract durable facts/preferences and persist to Vertex AI Memory Bank."""
    try:
        await callback_context.add_session_to_memory()
    except (ValueError, Exception) as e:
        print(f"Memory Bank write skipped or unavailable: {e}")
    return None


def generate_medicare_benefit_infographic(
    prompt: str,
    tool_context: ToolContext
) -> str:
    """Generates a visual Medicare benefit infographic or coverage breakdown chart using Gemini 3.1 Flash Lite Image model in global region.

    Performs two actions with the generated image:
    1. Saves image bytes with tool_context.save_artifact so it displays in the Playground Artifacts panel.
    2. Uploads the image bytes directly to a public Cloud Storage bucket and returns the public https URL.

    Args:
        prompt: Detailed visual prompt describing the Medicare benefit, plan comparison, or cost chart to generate.

    Returns:
        The public HTTPS URL of the generated infographic image in Cloud Storage.
    """
    try:
        # 1. Initialize genai.Client for global region on Vertex AI
        genai_client = genai.Client(
            vertexai=True,
            project=PROJECT_ID,
            location="global",
        )

        # 2. Generate content using gemini-3.1-flash-lite-image model
        response = genai_client.models.generate_content(
            model="gemini-3.1-flash-lite-image",
            contents=prompt,
            config=types.GenerateContentConfig(
                response_modalities=["TEXT", "IMAGE"],
            ),
        )

        image_bytes = None
        mime_type = "image/jpeg"

        if response.candidates and response.candidates[0].content and response.candidates[0].content.parts:
            for part in response.candidates[0].content.parts:
                if part.inline_data:
                    image_bytes = part.inline_data.data
                    mime_type = part.inline_data.mime_type or "image/jpeg"
                    break

        if not image_bytes:
            return "Failed to generate infographic: Model returned no image data."

        ext = "png" if "png" in mime_type else "jpg"
        filename = f"medicare_infographic_{uuid.uuid4().hex[:8]}.{ext}"

        # Action (1): Save image bytes to ADK Playground Artifacts panel using tool_context.save_artifact
        artifact_part = types.Part.from_bytes(data=image_bytes, mime_type=mime_type)
        tool_context.save_artifact(filename=filename, artifact=artifact_part)

        # Action (2): Upload image bytes directly to public GCS bucket (hardcoded string) and return public HTTPS URL
        storage_client = storage.Client(project=FIRESTORE_PROJECT_ID)
        bucket = storage_client.bucket(PUBLIC_GCS_BUCKET)
        blob = bucket.blob(f"infographics/{filename}")
        blob.upload_from_string(image_bytes, content_type=mime_type)

        public_url = f"https://storage.googleapis.com/{PUBLIC_GCS_BUCKET}/infographics/{filename}"
        return f"Successfully generated Medicare infographic. Artifact saved in session and published to public Cloud Storage: {public_url}"

    except Exception as e:
        return f"Error generating Medicare infographic: {str(e)}"


def generate_medicare_overview_video(
    prompt: str,
    tool_context: ToolContext
) -> str:
    """Generates a short overview video for Medicare benefits, plan items, or coverage guides using Google's Omni model (gemini-omni-flash-preview) in the global region.

    Performs two actions with the generated video:
    1. Saves video bytes with tool_context.save_artifact so it shows up in the Playground's Artifacts panel.
    2. Uploads video bytes directly to the public Cloud Storage bucket and returns its public HTTPS URL.

    Args:
        prompt: Detailed visual prompt describing the Medicare item or animated video to generate.

    Returns:
        The public HTTPS URL of the video uploaded to Cloud Storage (e.g. https://storage.googleapis.com/qwiklabs-gcp-03-d5d949e269a4-medicare-rag/videos/filename.mp4).
    """
    try:
        # 1. Initialize genai.Client for global region on Vertex AI
        genai_client = genai.Client(
            vertexai=True,
            project=PROJECT_ID,
            location="global",
        )

        # 2. Generate video using gemini-omni-flash-preview model
        interaction = genai_client.interactions.create(
            model="gemini-omni-flash-preview",
            input=prompt,
        )

        video_bytes = None
        if hasattr(interaction, "output_video") and interaction.output_video:
            raw = getattr(interaction.output_video, "data", None) or getattr(interaction.output_video, "bytes", None)
            if raw:
                video_bytes = base64.b64decode(raw) if isinstance(raw, str) else raw

        if not video_bytes and hasattr(interaction, "outputs"):
            for out in getattr(interaction, "outputs", []):
                raw = getattr(out, "data", None) or getattr(out, "bytes", None)
                if raw:
                    video_bytes = base64.b64decode(raw) if isinstance(raw, str) else raw
                    break

        if not video_bytes:
            return "Failed to generate video: Model returned no video data."

        filename = f"medicare_video_{uuid.uuid4().hex[:8]}.mp4"
        mime_type = "video/mp4"

        # Action (1): Save video bytes with tool_context.save_artifact for Playground Artifacts panel
        artifact_part = types.Part.from_bytes(data=video_bytes, mime_type=mime_type)
        tool_context.save_artifact(filename=filename, artifact=artifact_part)

        # Action (2): Upload video bytes directly to public Cloud Storage bucket (hardcoded string) and return public HTTPS URL
        storage_client = storage.Client(project=FIRESTORE_PROJECT_ID)
        bucket = storage_client.bucket(PUBLIC_GCS_BUCKET)
        blob = bucket.blob(f"videos/{filename}")
        blob.upload_from_string(video_bytes, content_type=mime_type)

        public_url = f"https://storage.googleapis.com/{PUBLIC_GCS_BUCKET}/videos/{filename}"
        return public_url

    except Exception as e:
        return f"Error generating Medicare video: {str(e)}"


def save_plan_to_user_profile(
    user_id: str,
    plan_id: str,
    plan_name: str,
    carrier: str,
    zip_code: str,
    monthly_premium: float = 0.0,
    annual_deductible: float = 0.0,
    max_out_of_pocket: float = 0.0,
    notes: str = ""
) -> str:
    """Saves a Medicare plan to the beneficiary's persistent profile in Cloud Firestore.

    Args:
        user_id: The unique identifier for the beneficiary (e.g. user_john_90210).
        plan_id: The Medicare contract/plan ID (e.g. H5216-001-2026).
        plan_name: Full name of the Medicare plan.
        carrier: Insurance carrier name.
        zip_code: Covered 5-digit US zip code.
        monthly_premium: Monthly plan premium in USD.
        annual_deductible: Annual plan deductible in USD.
        max_out_of_pocket: Annual maximum out-of-pocket limit in USD.
        notes: User or agent notes regarding why this plan was saved.

    Returns:
        Confirmation message that the plan was persisted in Cloud Firestore.
    """
    try:
        db = firestore.Client(project=FIRESTORE_PROJECT_ID)
        doc_id = f"{user_id}_{plan_id.replace('-', '_')}"
        doc_data = {
            "user_id": user_id,
            "plan_id": plan_id,
            "plan_name": plan_name,
            "carrier": carrier,
            "zip_code": zip_code,
            "monthly_premium": float(monthly_premium),
            "annual_deductible": float(annual_deductible),
            "max_out_of_pocket": float(max_out_of_pocket),
            "notes": notes,
            "saved_at": datetime.now(timezone.utc).isoformat(),
        }
        db.collection(FIRESTORE_COLLECTION).document(doc_id).set(doc_data)
        return f"Successfully saved plan '{plan_name}' ({plan_id}) to Cloud Firestore profile for user '{user_id}'."
    except Exception as e:
        return f"Error saving plan to Firestore: {str(e)}"


def get_user_saved_plans(user_id: str) -> str:
    """Retrieves all saved Medicare plans from Cloud Firestore for a beneficiary profile.

    Args:
        user_id: The unique identifier for the beneficiary (e.g. user_john_90210).

    Returns:
        Formatted summary of all plans saved in the beneficiary's Cloud Firestore profile.
    """
    try:
        db = firestore.Client(project=FIRESTORE_PROJECT_ID)
        docs = db.collection(FIRESTORE_COLLECTION).where("user_id", "==", user_id).stream()
        plans = [d.to_dict() for d in docs]

        if not plans:
            return f"No saved Medicare plans found in Firestore profile for user '{user_id}'."

        result = f"Saved Medicare Plans in Cloud Firestore Profile for '{user_id}':\n\n"
        for p in plans:
            result += (
                f"• [{p.get('plan_id', 'N/A')}] {p.get('plan_name', 'N/A')}\n"
                f"  Carrier: {p.get('carrier', 'N/A')} | Zip Code: {p.get('zip_code', 'N/A')}\n"
                f"  Monthly Premium: ${p.get('monthly_premium', 0.0):.2f}/mo | Deductible: ${p.get('annual_deductible', 0.0):.2f} | MOOP: ${p.get('max_out_of_pocket', 0.0):.2f}\n"
                f"  Notes: {p.get('notes', 'None')}\n"
                f"  Saved At: {p.get('saved_at', 'N/A')}\n\n"
            )
        return result
    except Exception as e:
        return f"Error querying Firestore profile: {str(e)}"


def lookup_medicare_plan(zip_code: str, plan_type: str = "all") -> str:
    """Looks up available Medicare Part C (Advantage) and Part D (Prescription) plans for a given zip code.

    Args:
        zip_code: The 5-digit US zip code.
        plan_type: Type of plan to look up ('advantage', 'prescription', or 'all').

    Returns:
        A string listing matching Medicare plans with monthly premiums, deductibles, ratings, dental/vision/hearing perks, and flex card allowances.
    """
    if not os.path.exists(DB_PATH):
        return f"Database not found at {DB_PATH}."

    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute(
        "SELECT id, name, carrier, type, monthly_premium, annual_deductible, max_out_of_pocket, star_rating, dental_vision_hearing, fitness_perks, details "
        "FROM medicare_plans WHERE zip_codes LIKE ?", 
        (f"%{zip_code}%",)
    )
    rows = cursor.fetchall()
    conn.close()

    if not rows:
        return f"No Medicare plans found matching zip code {zip_code} in the database."

    result = f"Real Medicare Plan Offerings for Zip Code {zip_code}:\n\n"
    for r in rows:
        p_id, name, carrier, p_type, premium, deductible, max_oop, rating, dvh, perks, details = r
        if plan_type == "all" or plan_type.lower() in p_type.lower():
            result += (
                f"• [{p_id}] {name}\n"
                f"  Carrier: {carrier} | Type: {p_type} | Rating: {rating}★\n"
                f"  Monthly Premium: ${premium:.2f}/mo | Annual Deductible: ${deductible:.2f} | Max Out-Of-Pocket: ${max_oop:.2f}\n"
                f"  Dental/Vision/Hearing: {dvh}\n"
                f"  Flex Allowance/Perks: {perks}\n"
                f"  Overview: {details}\n\n"
            )
    return result


def check_drug_coverage(drug_name: str, plan_id: str = "all") -> str:
    """Checks prescription drug coverage, formulary tier, estimated copay, and restrictions for a drug.

    Args:
        drug_name: Name of the prescription drug or medication (e.g. Eliquis, Atorvastatin, Metformin, Ozempic, or general prescription questions).
        plan_id: Medicare Plan ID or 'all' to check across plan formularies.

    Returns:
        Comprehensive coverage summary including formulary tier, copay range, prior authorization requirements, and official Medicare handbook rules.
    """
    if not os.path.exists(DB_PATH):
        return f"Database not found at {DB_PATH}."

    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    
    query_term = drug_name.strip().lower()
    
    if plan_id and plan_id.lower() != "all":
        cursor.execute(
            "SELECT drug_name, plan_id, tier, copay, prior_auth, quantity_limit, details "
            "FROM drug_formularies WHERE LOWER(drug_name) LIKE ? AND LOWER(plan_id) LIKE ?",
            (f"%{query_term}%", f"%{plan_id.lower()}%")
        )
    else:
        cursor.execute(
            "SELECT drug_name, plan_id, tier, copay, prior_auth, quantity_limit, details "
            "FROM drug_formularies WHERE LOWER(drug_name) LIKE ?",
            (f"%{query_term}%",)
        )
    
    rows = cursor.fetchall()
    conn.close()

    if rows:
        result = f"Prescription Drug Coverage & Formulary Details for '{drug_name}':\n\n"
        for r in rows:
            d_name, p_id, tier, copay, prior_auth, qty_limit, details = r
            result += (
                f"• [{d_name}] Plan ID: {p_id}\n"
                f"  Formulary Tier: {tier}\n"
                f"  Estimated Copay: {copay}\n"
                f"  Prior Authorization: {prior_auth} | Quantity Limit: {qty_limit}\n"
                f"  Details: {details}\n\n"
            )
        return result

    # Fallback: Search official Medicare Handbook RAG Engine & provide Part D rules + sample drugs
    handbook_info = search_official_medicare_handbook(f"Medicare Part D prescription drug coverage rules for {drug_name}")
    
    return (
        f"Formulary & Coverage Guidance for '{drug_name}':\n"
        f"While '{drug_name}' is not explicitly indexed in our local sample database, official Medicare Part D rules apply:\n\n"
        f"--- Official Medicare Handbook RAG Retrieval ---\n"
        f"{handbook_info}\n\n"
        f"(Note: Sample plans in local database include specific formulary tiers for: Eliquis, Atorvastatin, Metformin, and Ozempic.)"
    )


MEDICARE_HANDBOOK_CORPUS_NAME = "projects/517589332519/locations/us-central1/ragCorpora/5291843911369621504"


def search_official_medicare_handbook(query: str) -> str:
    """Searches the official 128-page Medicare & You Handbook (CMS Pub 10050) using Vertex AI RAG Engine for rules, Part A, B, C, D benefits, eligibility, and deductibles.

    Args:
        query: Keywords or natural language query regarding Medicare coverage, enrollment, or benefits.

    Returns:
        Top matching passages retrieved from the official 128-page Medicare handbook.
    """
    import vertexai
    from vertexai.preview import rag

    try:
        vertexai.init(project=PROJECT_ID, location="us-central1")
        resp = rag.retrieval_query(
            text=query,
            rag_resources=[rag.RagResource(rag_corpus=MEDICARE_HANDBOOK_CORPUS_NAME)],
            rag_retrieval_config=rag.RagRetrievalConfig(top_k=5),
        )
        contexts = getattr(resp.contexts, "contexts", [])
        passages = [c.text.strip() for c in contexts if getattr(c, "text", "").strip()]
        if passages:
            return "\n\n---\n\n".join(passages)
        
        # Fallback to local database search if RAG index is populating
        if os.path.exists(DB_PATH):
            conn = sqlite3.connect(DB_PATH)
            cursor = conn.cursor()
            terms = [w.strip() for w in query.replace("?", "").replace(",", "").split() if len(w) > 2]
            results = []
            for t in terms:
                if len(t) > 3:
                    cursor.execute("SELECT page_num, content FROM medicare_handbook WHERE page_num > 10 AND LOWER(content) LIKE ? LIMIT 3", (f"%{t.lower()}%",))
                    for p_num, content in cursor.fetchall():
                        if not any(r[0] == p_num for r in results):
                            results.append((p_num, content))
            conn.close()
            if results:
                res_str = f"Excerpts from official 2026 Medicare & You Handbook for query '{query}':\n\n"
                for page_num, content in results[:3]:
                    snippet = content.strip().replace("\n", " ")[:700]
                    res_str += f"--- Page {page_num} ---\n{snippet}...\n\n"
                return res_str

        return f"No specific handbook passages found for query: '{query}'."
    except Exception as e:
        return f"Retrieval failed for Medicare handbook RAG corpus: {e}"


def calculate_annual_out_of_pocket(monthly_premium: float, deductible: float, estimated_copays_per_month: float) -> str:
    """Calculates total estimated annual out-of-pocket costs for a Medicare plan.

    Args:
        monthly_premium: The monthly plan premium in USD.
        deductible: The annual deductible in USD.
        estimated_copays_per_month: Total estimated monthly drug copays in USD.

    Returns:
        Calculated total estimated annual out-of-pocket cost breakdown.
    """
    annual_premiums = monthly_premium * 12
    annual_copays = estimated_copays_per_month * 12
    total_cost = annual_premiums + deductible + annual_copays
    return (
        f"Annual Cost Summary:\n"
        f"- Annual Premiums (12 x ${monthly_premium:.2f}): ${annual_premiums:.2f}\n"
        f"- Annual Deductible: ${deductible:.2f}\n"
        f"- Estimated Annual Copays: ${annual_copays:.2f}\n"
        f"--------------------------------------------------\n"
        f"Total Estimated Out-Of-Pocket Cost: ${total_cost:.2f}/year"
    )


from google.adk.memory import VertexAiMemoryBankService


def memory_bank_service_builder():
    return VertexAiMemoryBankService(
        project=PROJECT_ID,
        location=MEMORY_BANK_LOCATION,
        agent_engine_id=MEMORY_BANK_ID,
    )


root_agent = Agent(
    name="medicare_navigator",
    model=Gemini(
        model=MODEL,
        retry_options=types.HttpRetryOptions(attempts=3),
    ),
    instruction=a2ui_instruction,
    code_executor=code_executor,
    tools=[
        PreloadMemoryTool(),
        lookup_medicare_plan,
        check_drug_coverage,
        search_official_medicare_handbook,
        calculate_annual_out_of_pocket,
        generate_medicare_benefit_infographic,
        generate_medicare_overview_video,
        save_plan_to_user_profile,
        get_user_saved_plans,
    ],
    after_model_callback=a2ui_callback,
    after_agent_callback=generate_memories_callback,
)

app = App(
    root_agent=root_agent,
    name="app",
)





