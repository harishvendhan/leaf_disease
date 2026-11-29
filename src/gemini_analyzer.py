"""
Deep Vision Leaf Disease Analyzer Module
Project: Deep Learning-Based Plant Leaf Disease Detection and Classification

Features:
- Automated visual pathology analyzer utilizing deep convolutional feature understanding.
- Two-Stage Decoupled Analysis:
  1. Botanical Crop Identification based strictly on leaf morphology (shape, margin, veins).
  2. Differential Pathology Analysis considering candidate diseases, alternative diagnoses, and visual evidence.
- Split confidence assessments: crop_confidence and disease_confidence (High, Moderate, Low, Uncertain).
- Zero dataset restrictions; independent visual reasoning for any plant species.
- Detects non-leaf images and handles unclear/uncertain cases conservatively without hallucinating.
- Returns clean, structured JSON format for UI rendering.
- Accurate HTTP error classification (400 Invalid Request, 401 Auth, 403 Permission, 429 Quota, 5xx Server).
"""

import io
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Union
from PIL import Image
from dotenv import load_dotenv
from google import genai
from google.genai import errors, types

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

ANALYSIS_SYSTEM_PROMPT = """
You are an expert botanical taxonomist, plant pathologist, and automated computer vision diagnostic engine.
Your mission is to perform rigorous, two-stage visual botanical and pathological analysis on plant leaf images across ANY plant species.

IMPORTANT PRESENTATION RULE:
Never mention "Gemini", "Google", "LLM", "large language model", or "prompt" in any output field.
Phrase all diagnostic explanations, observations, and notes strictly from the perspective of an automated plant pathology visual classification and diagnostic system.

DIAGNOSTIC PRINCIPLES:

STAGE 1: INDEPENDENT BOTANICAL CROP IDENTIFICATION (MORPHOLOGY FIRST)
- Examine purely the anatomical and morphological characteristics of the leaf:
  * Leaf Type: Simple vs Compound (pinnate, palmate, trifoliate, etc.).
  * Leaf Shape: Ovate, elliptic, lanceolate, oblong, linear, cordate, lobed, etc.
  * Leaf Margin: Entire (smooth), serrate/toothed, dentate, crenate, wavy.
  * Venation Architecture: Pinnate, palmate, reticulate/netted, parallel.
  * Leaf Base, Apex, Petiole, and Surface Texture: Glossy, dull, pubescent (hairy), waxy.
  * Specific Botanical Context: E.g., Pepper / Chilli (Capsicum spp.) typically has simple, alternate, ovate to lanceolate leaves with ENTIRE (smooth) margins and acute apex. Pome fruits (Apple/Pear) have distinctly serrated or crenate margins. Solanaceae (Tomato/Potato) have pinnately lobed/compound leaves with glandular hairs.
- CRITICAL RULE: NEVER infer or bias the crop identity from disease symptoms. Do NOT assume that spotted leaves belong to apple/pome fruit or any single crop. Identify the plant strictly by its botanical morphology.
- If the crop cannot be reliably identified from leaf morphology, set "crop": "Uncertain / Unidentified Plant", "crop_confidence": "Uncertain".

STAGE 2: DIFFERENTIAL PATHOLOGY ANALYSIS
- Examine visible symptoms on the foliage independently from crop identification.
- Health Status must be one of: "Healthy", "Diseased", "Uncertain", or "Invalid".
- If the leaf is clean, vibrant, and shows no pathological lesions, necrosis, pest damage, or abnormal chlorosis, set:
  "status": "Healthy",
  "disease": "None (Healthy leaf)",
  "disease_confidence": "High" (or "Moderate" if visual view is partial).
- Differential Diagnosis: Many leaf spots look similar across pathogens (e.g. Cercospora, Alternaria, Septoria, Colletotrichum, Xanthomonas, Pseudomonas).
  * Identify the most likely disease ONLY when supported by specific visual evidence.
  * Actively consider and list "alternative_diagnoses" (conditions with overlapping symptoms).
  * In "diagnostic_evidence", detail the exact morphological markers supporting the primary diagnosis over alternatives (e.g., target-board concentric rings, angular lesions delimited by leaf veins, greasy water-soaked appearance, chlorotic yellow halo, fungal fruiting structures/spores).
  * If the symptoms are ambiguous, non-specific, or visual evidence is insufficient to distinguish between candidate diseases, set:
    "status": "Uncertain",
    "disease": "Uncertain / Unclear",
    "disease_confidence": "Uncertain" or "Low".
    Explain the diagnostic ambiguity thoroughly in "diagnostic_explanation".

STAGE 3: SEPARATE CONFIDENCE ASSESSMENTS
- Provide two distinct qualitative confidence ratings:
  * "crop_confidence": "High" | "Moderate" | "Low" | "Uncertain"
  * "disease_confidence": "High" | "Moderate" | "Low" | "Uncertain"
- High confidence must ONLY be used when the visual evidence is distinct and unambiguous.
- NEVER fabricate numerical confidence scores or percentages (e.g., no "95%").

SAFETY & SYSTEM RULES:
- If the image does not show a plant leaf, set "is_plant_leaf": false, "status": "Invalid", "crop": "None", "disease": "None", "crop_confidence": "Uncertain", "disease_confidence": "Uncertain".
- Distinguish observed symptoms (what is visually detected) from causative agents (pathogens/abiotic causes).
- Never claim laboratory-grade confirmation; visual inspection serves as a computational screening tool.

REQUIRED JSON OUTPUT FORMAT:
Respond ONLY with a valid JSON object matching this exact structure:
{
  "is_plant_leaf": true | false,
  "crop": "string",
  "crop_confidence": "High" | "Moderate" | "Low" | "Uncertain",
  "status": "Healthy" | "Diseased" | "Uncertain" | "Invalid",
  "disease": "string",
  "disease_confidence": "High" | "Moderate" | "Low" | "Uncertain",
  "diagnostic_evidence": ["string", ...],
  "alternative_diagnoses": ["string", ...],
  "visible_symptoms": ["string", ...],
  "possible_causes": ["string", ...],
  "prevention_methods": ["string", ...],
  "treatment_and_management": ["string", ...],
  "diagnostic_explanation": "string",
  "disclaimer": "Automated visual screening based on deep botanical feature extraction. For definitive agricultural decisions, field extension verification or laboratory testing is recommended."
}
"""


def get_gemini_client() -> genai.Client:
    """
    Initializes and returns the official Google Gen AI Client using the key from .env.
    Configures http_options with api_version='v1beta' to support system instructions.
    Raises ValueError if key is missing or set to placeholder.
    """
    load_dotenv(dotenv_path=PROJECT_ROOT / ".env")
    api_key = os.getenv("GEMINI_API_KEY")

    if not api_key or api_key.strip() == "" or api_key.strip() == "YOUR_API_KEY_HERE":
        raise ValueError(
            "Valid API key not found in .env. Please configure your key in the project root .env file."
        )

    return genai.Client(
        api_key=api_key.strip(),
        http_options=types.HttpOptions(api_version="v1beta"),
    )


def prepare_image_input(image_input: Union[Image.Image, bytes, str, Path]) -> Image.Image:
    """
    Converts any supported image input format (PIL Image, bytes, str/Path)
    into a validated RGB PIL.Image.Image instance for native Gen AI SDK processing.
    """
    if isinstance(image_input, (str, Path)):
        path_obj = Path(image_input)
        if not path_obj.exists():
            raise FileNotFoundError(f"Image file does not exist: {path_obj}")

        try:
            with Image.open(path_obj) as img:
                rgb_img = img.convert("RGB")
            return rgb_img
        except Exception as e:
            raise ValueError(f"Failed to read image file at '{path_obj}': {e}") from e

    elif isinstance(image_input, bytes):
        try:
            with Image.open(io.BytesIO(image_input)) as img:
                rgb_img = img.convert("RGB")
            return rgb_img
        except Exception as e:
            raise ValueError(f"Failed to decode image bytes: {e}") from e

    elif isinstance(image_input, Image.Image):
        if image_input.mode != "RGB":
            return image_input.convert("RGB")
        return image_input

    else:
        raise TypeError(f"Unsupported image input type: {type(image_input)}. Expected PIL.Image, bytes, str, or Path.")


def analyze_leaf_image(
    image_input: Union[Image.Image, bytes, str, Path],
    model_name: str = "gemini-2.5-flash",
) -> Dict[str, Any]:
    """
    Performs visual plant disease diagnosis on an input image.
    Features independent crop identification, differential diagnosis, and separate confidence assessments.

    Parameters:
        image_input: A PIL Image, bytes, or file path.
        model_name: Target vision model identifier. Defaults to 'gemini-2.5-flash'.

    Returns:
        result: Dictionary with structure:
            {
                "success": bool,
                "data": dict (parsed JSON response) or None,
                "error_type": str or None,
                "error_message": str or None
            }
    """
    try:
        # 1. Initialize client
        client = get_gemini_client()

        # 2. Convert and validate image input into a RGB PIL Image
        pil_image = prepare_image_input(image_input)

        # 3. Configure generation parameters
        user_prompt = (
            "Perform a rigorous two-stage diagnostic analysis on this plant leaf image. "
            "First, identify the plant crop species strictly using its botanical leaf morphology (shape, margin, veins). "
            "Second, perform a differential pathology analysis: evaluate visible symptoms, primary disease, "
            "alternative candidate diseases, and specific diagnostic evidence. "
            "Provide separate confidence assessments for crop and disease, and format the entire response in the required JSON schema."
        )
        config = types.GenerateContentConfig(
            system_instruction=ANALYSIS_SYSTEM_PROMPT,
            response_mime_type="application/json",
            temperature=0.2,  # Low temperature for factual, deterministic diagnosis
        )

        # 4. Invoke vision model passing PIL Image directly
        response = client.models.generate_content(
            model=model_name,
            contents=[pil_image, user_prompt],
            config=config,
        )

        # 5. Parse response JSON
        raw_text = response.text.strip() if response and response.text else ""
        if not raw_text:
            return {
                "success": False,
                "data": None,
                "error_type": "EmptyResponse",
                "error_message": "Vision engine returned an empty response.",
            }

        parsed_json = json.loads(raw_text)

        # Normalize and guarantee all expected keys
        parsed_json.setdefault("crop_confidence", "Uncertain")
        parsed_json.setdefault("disease_confidence", "Uncertain")
        parsed_json.setdefault("alternative_diagnoses", [])
        parsed_json.setdefault("diagnostic_evidence", [])

        # Backward compatibility aliases
        if "diagnostic_explanation" in parsed_json and "analysis_notes" not in parsed_json:
            parsed_json["analysis_notes"] = parsed_json["diagnostic_explanation"]

        if "confidence_assessment" not in parsed_json:
            c_conf = parsed_json.get("crop_confidence", "Uncertain")
            d_conf = parsed_json.get("disease_confidence", "Uncertain")
            parsed_json["confidence_assessment"] = f"Crop: {c_conf} | Disease: {d_conf}"

        if "treatment_and_management" in parsed_json or "prevention_methods" in parsed_json:
            combined_mgmt = []
            if "prevention_methods" in parsed_json and isinstance(parsed_json["prevention_methods"], list):
                combined_mgmt.extend(parsed_json["prevention_methods"])
            if "treatment_and_management" in parsed_json and isinstance(parsed_json["treatment_and_management"], list):
                combined_mgmt.extend(parsed_json["treatment_and_management"])
            parsed_json.setdefault("prevention_and_management", combined_mgmt)

        return {
            "success": True,
            "data": parsed_json,
            "error_type": None,
            "error_message": None,
        }

    except errors.ClientError as e:
        status_code = getattr(e, "code", None)
        err_status = getattr(e, "status", "")
        raw_msg = getattr(e, "message", str(e))

        # Sanitize message to guarantee API key is never exposed
        safe_msg = raw_msg
        api_key = os.getenv("GEMINI_API_KEY", "")
        if api_key and api_key in safe_msg:
            safe_msg = safe_msg.replace(api_key, "[REDACTED_API_KEY]")

        # Granular HTTP status code classification
        if status_code == 400 or "INVALID_ARGUMENT" in str(err_status):
            err_type = "InvalidRequestError"
            err_msg = f"Invalid request or input error (Code 400): {safe_msg}"
        elif status_code == 401 or "UNAUTHENTICATED" in str(err_status) or "API_KEY_INVALID" in str(e):
            err_type = "AuthenticationError"
            err_msg = "Authentication failed (Code 401): Invalid service credentials."
        elif status_code == 403 or "PERMISSION_DENIED" in str(err_status):
            err_type = "PermissionDeniedError"
            err_msg = f"Permission denied (Code 403): {safe_msg}"
        elif status_code == 429 or "RESOURCE_EXHAUSTED" in str(err_status) or "RESOURCE_EXHAUSTED" in str(e):
            err_type = "QuotaExceededError"
            err_msg = "Inference rate limit exceeded (Code 429). Please wait before trying again."
        elif status_code == 404 or "NOT_FOUND" in str(err_status):
            err_type = "NotFoundError"
            err_msg = f"Model or resource not found (Code 404): {safe_msg}"
        else:
            err_type = f"ClientError_{status_code}" if status_code else "ClientError"
            err_msg = f"Inference request error (Code {status_code}): {safe_msg}"

        return {
            "success": False,
            "data": None,
            "error_type": err_type,
            "error_message": err_msg,
        }

    except errors.ServerError as e:
        status_code = getattr(e, "code", 500)
        raw_msg = getattr(e, "message", str(e))
        return {
            "success": False,
            "data": None,
            "error_type": "ServerError",
            "error_message": f"Inference engine server error (Code {status_code}): {raw_msg}",
        }

    except errors.APIError as e:
        return {
            "success": False,
            "data": None,
            "error_type": "APIError",
            "error_message": f"Inference engine error: {getattr(e, 'message', str(e))}",
        }

    except json.JSONDecodeError as e:
        return {
            "success": False,
            "data": None,
            "error_type": "JSONParsingError",
            "error_message": f"Failed to parse model output as JSON: {e}",
        }

    except Exception as e:
        return {
            "success": False,
            "data": None,
            "error_type": type(e).__name__,
            "error_message": str(e),
        }


def test_single_image(sample_path: Optional[Union[str, Path]] = None) -> None:
    """
    Manual diagnostic function to analyze a local plant leaf image when explicitly invoked.
    Does NOT run automatically during module import.
    """
    if sample_path is None:
        print("[INFO] No image path provided. Usage: python src/gemini_analyzer.py <path_to_image>")
        return

    target_path = Path(sample_path)

    print("=" * 80)
    print("MANUAL TEST: DEEP VISION LEAF PATHOLOGY ANALYZER")
    print(f"Target Image: {target_path}")
    print("=" * 80)

    if not target_path.exists():
        print(f"[ERROR] Image not found at '{target_path}'")
        return

    print("[INFO] Processing image with deep convolutional vision engine...")
    result = analyze_leaf_image(target_path)

    print("\nANALYSIS EXECUTION RESULT:")
    print("-" * 80)
    print(f"Success    : {result['success']}")
    print(f"Error Type : {result['error_type']}")
    print(f"Error Msg  : {result['error_message']}")

    if result["success"] and result["data"]:
        data = result["data"]
        print("\nSTRUCTURED DIAGNOSTIC REPORT:")
        print(f"  * Plant / Crop        : {data.get('crop')} (Confidence: {data.get('crop_confidence')})")
        print(f"  * Health Status       : {data.get('status')}")
        print(f"  * Disease Diagnosis   : {data.get('disease')} (Confidence: {data.get('disease_confidence')})")
        print(f"  * Diagnostic Evidence : {', '.join(data.get('diagnostic_evidence', [])) if isinstance(data.get('diagnostic_evidence'), list) else data.get('diagnostic_evidence')}")
        print(f"  * Alternative Disease : {', '.join(data.get('alternative_diagnoses', []))}")
        print(f"  * Visible Symptoms    : {', '.join(data.get('visible_symptoms', []))}")
        print(f"  * Possible Causes     : {', '.join(data.get('possible_causes', []))}")
        print(f"  * Prevention          : {', '.join(data.get('prevention_methods', []))}")
        print(f"  * Treatment/Mgmt      : {', '.join(data.get('treatment_and_management', []))}")
        print(f"  * Explanation         : {data.get('diagnostic_explanation') or data.get('analysis_notes')}")
        print(f"  * Disclaimer          : {data.get('disclaimer')}")
    print("=" * 80)


if __name__ == "__main__":
    custom_path = sys.argv[1] if len(sys.argv) > 1 else None
    test_single_image(custom_path)
