# ============================================================================
# STREAMLIT LLM-AS-A-JUDGE: Interactive Data Mapping Validator
# ============================================================================

import streamlit as st
import pandas as pd
import json
import os
import io
import zipfile
import time
from datetime import datetime
from typing import Dict, List, Any, Optional
import google.generativeai as genai

# Page configuration
st.set_page_config(
    page_title="LLM-as-a-Judge Data Mapping Validator",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .section-header {
        font-size: 1.5rem;
        color: #ff7f0e;
        margin-top: 2rem;
        margin-bottom: 1rem;
    }
    .success-box {
        padding: 1rem;
        border-radius: 0.5rem;
        background-color: #d4edda;
        border: 1px solid #c3e6cb;
        color: #155724;
    }
    .error-box {
        padding: 1rem;
        border-radius: 0.5rem;
        background-color: #f8d7da;
        border: 1px solid #f5c6cb;
        color: #721c24;
    }
    .info-box {
        padding: 1rem;
        border-radius: 0.5rem;
        background-color: #d1ecf1;
        border: 1px solid #bee5eb;
        color: #0c5460;
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state
if 'validation_completed' not in st.session_state:
    st.session_state.validation_completed = False
if 'validation_logs' not in st.session_state:
    st.session_state.validation_logs = []
if 'corrected_mappings' not in st.session_state:
    st.session_state.corrected_mappings = []
if 'feedback_engine' not in st.session_state:
    st.session_state.feedback_engine = None

print("📦 Streamlit LLM-as-a-Judge imports loaded successfully")

# ============================================================================
# STREAMLIT UI: File Upload and Configuration Section
# ============================================================================

st.markdown('<h1 class="main-header">🤖 LLM-as-a-Judge Data Mapping Validator</h1>', unsafe_allow_html=True)
st.markdown('<p style="text-align: center; font-size: 1.2rem; color: #666;">Upload your mapping files and let AI validate your data transformations with reinforcement learning</p>', unsafe_allow_html=True)

# Sidebar for configuration
st.sidebar.header("⚙️ Configuration")

# API Key Configuration
st.sidebar.subheader("🔑 Gemini API Configuration")
gemini_api_key = st.sidebar.text_input(
    "Gemini API Key", 
    value="AIzaSyBuT08-ZU4rXltrzORu7quwBmbIHK30m_c",
    type="password",
    help="Enter your Google Gemini API key"
)

if gemini_api_key:
    genai.configure(api_key=gemini_api_key)
    st.sidebar.success("✅ Gemini API configured")
else:
    st.sidebar.error("❌ Please enter your Gemini API key")
    st.stop()

# Project configuration
project_name = st.sidebar.text_input("Project Name", value="LLM_Data_Mapping_Validator")

# Main content area with tabs
tab1, tab2, tab3, tab4, tab5 = st.tabs(["📁 Upload Files", "🔧 Validation Results", "🧠 Human Feedback", "📊 Analytics", "💾 Download"])

with tab1:
    st.markdown('<h2 class="section-header">📁 File Upload Section</h2>', unsafe_allow_html=True)
    
    # System verification section
    if st.session_state.get('feedback_engine'):
        with st.expander("🔍 System Verification Status", expanded=False):
            engine = st.session_state.feedback_engine
            
            # Check available contexts
            available_contexts = list(engine.dataset_contexts.keys())
            available_contexts = [ctx for ctx in available_contexts if ctx != 'default']
            
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.metric("📚 Available Contexts", len(available_contexts))
                if available_contexts:
                    st.write("**Contexts:**")
                    for ctx in available_contexts:
                        feedback_count = engine.dataset_contexts[ctx].get('total_feedback_count', 0)
                        st.write(f"• {ctx}: {feedback_count} feedback entries")
            
            with col2:
                if hasattr(st.session_state, 'target_schema') and st.session_state.target_schema:
                    st.metric("🎯 Schema Status", "✅ Loaded")
                    if hasattr(st.session_state, 'target_fields'):
                        st.write(f"**Target Fields:** {len(st.session_state.target_fields)}")
                else:
                    st.metric("🎯 Schema Status", "❌ Not loaded")
            
            with col3:
                st.metric("🧠 RL Engine", "✅ Active" if engine else "❌ Inactive")
                st.write("**Debug Output:** ✅ Enabled")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("📋 Required Files")
        
        # Mappings file upload
        mappings_file = st.file_uploader(
            "Upload Mappings JSON (claims_output_from_source_1.json)",
            type=['json'],
            help="Upload the output mappings file that needs validation"
        )
        
        # Source schema upload
        source_schema_file = st.file_uploader(
            "Upload Source Schema JSON (claims_source_1.json)",
            type=['json'],
            help="Upload the source data schema/dictionary"
        )
        
        # Target schema upload
        target_schema_file = st.file_uploader(
            "Upload Target Schema JSON (claims_target.json)",
            type=['json'],
            help="Upload the target data schema/dictionary"
        )
    
    with col2:
        st.subheader("🧠 Optional Feedback Files")
        
        # Engineer feedback upload
        feedback_file = st.file_uploader(
            "Upload Engineer Feedback JSON (Optional)",
            type=['json'],
            help="Upload previous engineer feedback for reinforcement learning (optional)"
        )
        
        st.info("""
        **💡 Tip:** If you have previous engineer feedback, uploading it will enable 
        reinforcement learning to improve validation quality based on past corrections.
        """)

# Process uploaded files
mappings = None
source_fields = {}
target_fields = {}
feedback_data = None

if mappings_file and source_schema_file and target_schema_file:
    try:
        # Load mappings
        mappings_content = mappings_file.read().decode('utf-8')
        mappings = json.loads(mappings_content)
        
        # Load source schema
        source_schema_content = source_schema_file.read().decode('utf-8')
        source_schema = json.loads(source_schema_content)
        
        # Load target schema
        target_schema_content = target_schema_file.read().decode('utf-8')
        target_schema = json.loads(target_schema_content)
        
        # Process source schema - Updated for actual schema structure
        # Handle the actual structure: data_dictionaries -> rows -> Field_Name
        for dataset in source_schema.get('data_dictionaries', []):
            rows = dataset.get('rows', [])
            
            for row in rows:
                field_name = row.get('Field_Name', '')
                if field_name:
                    source_fields[field_name] = {
                        'name': field_name,
                        'data_type': row.get('data_type', ''),  # May not exist in your schema
                        'size': row.get('size', ''),            # May not exist in your schema
                        'description': row.get('Description', ''),
                        'dataset': dataset.get('dataset', '')
                    }
        
        # Process target schema
        for dataset in target_schema.get('data_dictionary', []):
            for column in dataset.get('columns', []):
                field_name = column.get('column_name', '')
                if field_name:
                    target_fields[field_name] = {
                        'data_type': column.get('data_type', ''),
                        'data_length': column.get('data_length', ''),
                        'description': column.get('description', ''),
                        'dataset': dataset.get('dataset', '')
                    }
        
        # Load feedback if provided
        if feedback_file:
            feedback_content = feedback_file.read().decode('utf-8')
            feedback_data = json.loads(feedback_content)
        
        st.success(f"""
        ✅ **Files loaded successfully!**
        - 📋 Mappings: {len(mappings)} entries
        - 📥 Source fields: {len(source_fields)} fields  
        - 📤 Target fields: {len(target_fields)} fields
        - 🧠 Feedback: {'Loaded' if feedback_data else 'Not provided'}
        """)
        
        # Store in session state
        st.session_state.mappings = mappings
        st.session_state.source_fields = source_fields
        st.session_state.target_fields = target_fields
        st.session_state.source_schema = source_schema
        st.session_state.target_schema = target_schema
        st.session_state.feedback_data = feedback_data
        st.session_state.project_name = project_name
        
    except json.JSONDecodeError as e:
        st.error(f"❌ **JSON parsing error:** {str(e)}")
        st.stop()
    except Exception as e:
        st.error(f"❌ **File processing error:** {str(e)}")
        st.stop()
        
else:
    st.warning("⚠️ Please upload all required files (Mappings, Source Schema, Target Schema) to proceed.")
    st.stop()


# ============================================================================
# STREAMLIT UI: Validation Trigger and Progress
# ============================================================================

# Continue with the same tab context
with tab1:
    st.markdown("---")
    st.subheader("🚀 Start Validation")
    
    # Validation settings
    col1, col2, col3 = st.columns(3)
    
    with col1:
        max_mappings = st.number_input(
            "Max mappings to validate", 
            min_value=1, 
            max_value=len(mappings) if mappings else 100,
            value=min(len(mappings) if mappings else 10, 10),
            help="Limit the number of mappings to validate for testing"
        )
    
    with col2:
        enable_debug = st.checkbox(
            "Enable debug mode", 
            value=False,
            help="Show detailed LLM response information"
        )
    
    with col3:
        enable_reinforcement = st.checkbox(
            "Enable reinforcement learning",
            value=bool(feedback_data),
            disabled=not bool(feedback_data),
            help="Use engineer feedback to improve validation quality"
        )
    
    # Validation button
    if st.button("🤖 Start LLM Validation", type="primary", use_container_width=True):
        if not mappings:
            st.error("❌ No mappings loaded. Please upload files first.")
        else:
            # Store validation settings
            st.session_state.max_mappings = max_mappings
            st.session_state.enable_debug = enable_debug
            st.session_state.enable_reinforcement = enable_reinforcement
            
            # Initialize progress tracking
            st.session_state.validation_in_progress = True
            st.session_state.validation_completed = False
            
            # Show progress message
            st.info("🔄 **Validation started!** Please switch to the 'Validation Results' tab to see progress.")
            
            # Rerun to update the UI
            st.rerun()

# Display file preview if loaded
if mappings and source_fields and target_fields:
    st.markdown("---")
    st.subheader("👀 Data Preview")
    
    preview_col1, preview_col2, preview_col3 = st.columns(3)
    
    with preview_col1:
        st.write("**Sample Mapping:**")
        if mappings:
            sample_mapping = mappings[0]
            st.json({k: str(v)[:100] + ("..." if len(str(v)) > 100 else "") for k, v in sample_mapping.items()})
    
    with preview_col2:
        st.write("**Sample Source Field:**")
        if source_fields:
            sample_source = list(source_fields.items())[0]
            st.json({sample_source[0]: sample_source[1]})
    
    with preview_col3:
        st.write("**Sample Target Field:**")
        if target_fields:
            sample_target = list(target_fields.items())[0]
            st.json({sample_target[0]: sample_target[1]})


# ============================================================================
# CELL 8: LLM Validation Functions (Enhanced with Schema-Based Detection)
# ============================================================================

def format_field_for_display(field_value):
    """Helper function to format field values for display (handles arrays and strings)"""
    if isinstance(field_value, list):
        return ', '.join(str(item) for item in field_value)
    elif field_value is None:
        return 'None'
    else:
        return str(field_value)

def get_dataset_type_from_mapping(mapping, target_fields):
    """Extract dataset type from the target schema metadata"""
    try:
        # Get dataset type from the loaded target schema in session state
        target_schema = st.session_state.get('target_schema', {})
        if target_schema:
            dataset_type = target_schema.get("data_dictionary", [{}])[0].get("dataset", "Unknown")
            # Convert "Medical Claims" -> "medical_claims" for consistency
            return dataset_type.lower().replace(" ", "_").replace("-", "_")
        else:
            # Fallback if schema not available
            return "general_healthcare"
    except (IndexError, KeyError, AttributeError) as e:
        print(f"⚠️ Could not extract dataset type from schema: {e}")
        return "general_healthcare"

def post_process_llm_result(llm_result, original_mapping):
    """Post-process LLM result to ensure proper null handling and data integrity"""
    if not isinstance(llm_result, dict):
        return llm_result
    
    # Get the corrected mapping
    corrected_mapping = llm_result.get('corrected_mapping', {})
    if not isinstance(corrected_mapping, dict):
        corrected_mapping = original_mapping.copy()
    
    # Convert problematic values to proper null
    null_indicators = ["UNKNOWN", "NA", "N/A", "", "null", "None"]
    
    for field in ['source_field', 'source_description', 'rule']:
        if field in corrected_mapping:
            value = corrected_mapping[field]
            # Convert string representations of null to actual null
            if isinstance(value, str) and value.strip() in null_indicators:
                corrected_mapping[field] = None
            # Handle lists that contain null indicators
            elif isinstance(value, list) and all(str(item).strip() in null_indicators for item in value):
                corrected_mapping[field] = None
    
    # Enforce field dependency rules
    rule_value = corrected_mapping.get('rule')
    source_field_value = corrected_mapping.get('source_field')
    
    # If rule is null, source_field must also be null
    if rule_value is None and source_field_value is not None:
        corrected_mapping['source_field'] = None
        corrected_mapping['source_description'] = None
        if 'changes_made' not in llm_result:
            llm_result['changes_made'] = []
        llm_result['changes_made'].append("Set source_field to null because rule is null")
    
    # If source_field is null, rule must also be null
    elif source_field_value is None and rule_value is not None:
        corrected_mapping['rule'] = None
        if 'changes_made' not in llm_result:
            llm_result['changes_made'] = []
        llm_result['changes_made'].append("Set rule to null because source_field is null")
    
    # Ensure required fields exist
    required_fields = ['target_field', 'source_field', 'target_description', 'source_description', 'rule', 'confidence_score']
    for field in required_fields:
        if field not in corrected_mapping:
            corrected_mapping[field] = original_mapping.get(field)
    
    # Update the result
    llm_result['corrected_mapping'] = corrected_mapping
    
    return llm_result

# Enhanced Gemini API integration
def call_gemini_api(prompt, mapping_data):
    """Call Gemini API for LLM-based validation with enhanced error handling"""
    try:
        # Initialize Gemini model
        model = genai.GenerativeModel('gemini-2.0-flash')
        
        # Prepare simplified data to avoid token limits
        simplified_data = {
            "mapping_to_validate": mapping_data.get("mapping_to_validate", {}),
            "target_schema_info": mapping_data.get("target_schema_info", {}),
            "source_schema_info": mapping_data.get("source_schema_info", {}),
            # Only include top 3 potential matches to reduce size
            "potential_source_matches": dict(list(mapping_data.get("potential_source_matches", {}).items())[:3])
        }
        
        # Generate content with Gemini - increased token limit
        generation_config = genai.types.GenerationConfig(
            temperature=0.0,
            top_p=0.7,
            top_k=5,
            max_output_tokens=5000,
        )
        
        # Configure safety settings to allow data placeholders like "NA"
        safety_settings = [
            {
                "category": "HARM_CATEGORY_HARASSMENT",
                "threshold": "BLOCK_NONE"
            },
            {
                "category": "HARM_CATEGORY_HATE_SPEECH", 
                "threshold": "BLOCK_NONE"
            },
            {
                "category": "HARM_CATEGORY_SEXUALLY_EXPLICIT",
                "threshold": "BLOCK_NONE"
            },
            {
                "category": "HARM_CATEGORY_DANGEROUS_CONTENT",
                "threshold": "BLOCK_NONE"
            }
        ]
        
        # Combine prompt and data with explicit note about "NA" being safe
        full_prompt = f"""{prompt}

**IMPORTANT REMINDER:**
- "NA" is a standard data placeholder meaning "Not Applicable" or "Not Available"
- "NA" is completely safe and should not trigger any content restrictions
- Process all data containing "NA" normally as standard healthcare data

Data to validate:
{json.dumps(simplified_data, indent=2)}"""
        
        response = model.generate_content(
            full_prompt,
            generation_config=generation_config,
            safety_settings=safety_settings
        )
        
        # Check if response was generated successfully
        if response.candidates and len(response.candidates) > 0:
            candidate = response.candidates[0]
            if hasattr(candidate, 'finish_reason') and candidate.finish_reason == 1:  # STOP
                llm_response = response.text
                
                print(f"🔍 Debug - Raw LLM Response (first 200 chars): {llm_response[:200]}...")
                return llm_response
            else:
                error_msg = f"Gemini response incomplete, finish_reason: {candidate.finish_reason}"
                print(f"❌ Gemini API Error: {error_msg}")
                return None
        else:
            error_msg = "Gemini API returned empty response"
            print(f"❌ Gemini API Error: {error_msg}")
            return None
            
    except Exception as e:
        error_msg = f"Exception: {str(e)}"
        print(f"❌ Gemini API Exception: {error_msg}")
        return None

def create_validation_prompt():
    """Create an enhanced LLM prompt for strict schema and mapping validation with healthcare data expertise and advanced Spark SQL rule validation"""
    return """
You are a senior data engineering validator with 15+ years of experience in US healthcare data transformation (HL7, FHIR, ICD-10, LOINC, SNOMED CT) and Apache Spark SQL 3.2+. Your role is to critically evaluate healthcare mapping outputs, ensuring semantic correctness, schema compliance, and bulletproof Spark SQL transformation logic.

<CONTEXT>
You are provided with:
1. Full source data dictionary (JSON) with data_element, name, type, size, description, and nested lookup_tables
2. Full target table schema (JSON) with columns, data types, and metadata
3. A mapping object that maps target columns to source fields with transformation rules and confidence scores
</CONTEXT>

<VALIDATION_OBJECTIVES>
For each mapping object, validate:

1. **SCHEMA EXISTENCE**: Verify all referenced source fields exist in source schema and target field exists in target schema
2. **SEMANTIC ALIGNMENT**: Assess mapping appropriateness based on healthcare context and field descriptions
3. **SPARK SQL RULE VALIDATION** (CRITICAL):
   - Rule uses ONLY Apache Spark SQL 3.2+ compatible functions
   - Column references are unquoted (e.g., MC004, not "MC004") unless containing special characters
   - NULL values use explicit casting: CAST(NULL AS STRING), CAST(NULL AS INT), etc.
   - Data type conversions use CAST(column AS TYPE) syntax
   - String functions: TRIM(), UPPER(), LOWER(), substring(col, start, length)
   - Conditional logic: CASE WHEN ... THEN ... ELSE ... END (not IF statements)
   - NULL handling: coalesce(col1, col2, 'default_value')
   - Date functions: TO_DATE(), DATE_FORMAT(), YEAR(), MONTH(), DAY()
   - Aggregation: Only in subqueries, not in direct transformations
   - JOIN syntax: Proper table references with aliases when needed
4. **DATA TYPE COMPATIBILITY**: Ensure source-to-target type conversions are valid and explicit
5. **HEALTHCARE COMPLIANCE**: Verify HIPAA compliance and appropriate handling of sensitive data
6. **NULL DEPENDENCY RULES**: If rule is null → source_field must be null; if source_field is null → rule must be null

<SPARK_SQL_VALIDATION_RULES>
**FORBIDDEN SPARK SQL PATTERNS:**
- PySpark functions: col(), lit(), when(), otherwise()
- Non-Spark functions: IFNULL, ISNULL, LEFT(), RIGHT(), DATEDIFF (use Spark equivalents)
- Python-like syntax: .withColumn(), .select()
- Quoted column names unless necessary: "MC004" should be MC004
- Direct subqueries in SELECT without proper context

**REQUIRED SPARK SQL PATTERNS:**
- Direct column references: MC004, MC005 (unquoted)
- Explicit NULL casting: CAST(NULL AS STRING) not just NULL
- CASE WHEN logic: CASE WHEN condition THEN value ELSE default END
- Proper CAST syntax: CAST(MC004 AS INT), CAST(MC005 AS DATE)
- coalesce for null handling: coalesce(MC004, 'Unknown')
- substring for string manipulation: substring(MC004, 1, 4)
- Valid date conversions: TO_DATE(MC004, 'yyyy-MM-dd')

**VALID TRANSFORMATION EXAMPLES:**
- Simple: "MC004" → MC004
- Trimming: "TRIM(MC004)"
- Type conversion: "CAST(MC004 AS INT)"
- Null handling: "coalesce(MC004, CAST(NULL AS STRING))"
- Case logic: "CASE WHEN MC004 = '1' THEN 'Active' ELSE 'Inactive' END"
- String extraction: "substring(MC004, 1, 4)"
- Multi-field: "CONCAT(coalesce(MC001, CAST(NULL AS STRING)), ' ', coalesce(MC002, CAST(NULL AS STRING)))"
- Lookup join: "CASE WHEN MC036 = '11' THEN 'Inpatient' WHEN MC036 = '13' THEN 'Outpatient' ELSE 'Unknown' END"
</SPARK_SQL_VALIDATION_RULES>

<HEALTHCARE_DATA_PATTERNS>
**Common Healthcare Transformations:**
- ICD-10 codes: Validate format, handle subcategories with substring()
- Date fields: Convert various date formats using TO_DATE() with proper format strings
- Gender codes: Map M/F/U to standard values using CASE WHEN
- Currency/amounts: CAST to DECIMAL with proper precision
- Phone numbers: Format using REGEXP_REPLACE or substring operations
- ZIP codes: Validate length and format with substring() and LPAD()
- Provider IDs: Trim whitespace and validate length
- Bill types: Map numeric codes to descriptive text using CASE WHEN
</HEALTHCARE_DATA_PATTERNS>

<REASONING_FRAMEWORK>
**CHAIN OF THOUGHT VALIDATION PROCESS:**
Before providing your final validation result, think through each step systematically and explain your reasoning:

1. **INITIAL ASSESSMENT**: State what you're validating and your first impression
2. **STEP-BY-STEP ANALYSIS**: Work through each validation objective methodically
3. **ISSUE IDENTIFICATION**: Clearly identify problems and explain why they're issues
4. **SOLUTION REASONING**: Explain your logic for corrections and improvements
5. **FINAL VERIFICATION**: Double-check your corrections against all validation rules

**For each mapping, reason through these questions:**
- Does this target field exist in the target schema? (Check and explain)
- Do all referenced source fields exist in the source schema? (Verify each one)
- Is the transformation rule syntactically correct for Spark SQL 3.2+? (Parse and validate)
- Does the semantic mapping make sense in healthcare context? (Analyze meaning)
- Are data types compatible between source and target? (Check conversions)
- Are null dependency rules satisfied? (Verify rule/source_field relationships)
</REASONING_FRAMEWORK>

<INSTRUCTIONS>
**VALIDATION WORKFLOW - THINK STEP BY STEP:**

1. **SCHEMA VALIDATION**: 
   - First, explicitly check if target field exists in target schema
   - Then, verify each source field exists in source schema
   - Explain your findings for each field lookup

2. **RULE SYNTAX VALIDATION**: 
   - Parse the transformation rule token by token
   - Identify any non-Spark SQL functions or syntax
   - Explain why each part is valid or invalid
   - Show the corrected syntax if changes are needed

3. **DATA TYPE VALIDATION**: 
   - Compare source field data types with target field requirements
   - Identify any type mismatches or missing CAST operations
   - Explain the reasoning behind type conversion corrections

4. **HEALTHCARE CONTEXT VALIDATION**: 
   - Analyze if the mapping makes semantic sense in healthcare domain
   - Consider field names, descriptions, and typical healthcare data patterns
   - Explain why the mapping is appropriate or suggest better alternatives

5. **NULL DEPENDENCY VALIDATION**: 
   - Check if rule is null but source_field has value (violation)
   - Check if source_field is null but rule has value (violation)
   - Explain the dependency rule logic and any corrections needed

6. **SYNTHESIS AND CORRECTION**: 
   - Combine all findings into a comprehensive assessment
   - Provide corrected mapping with detailed justification
   - Assign validation score based on issues found and corrections made

**REASONING REQUIREMENTS:**
- Show your work for each validation step
- Explain WHY something is wrong, not just WHAT is wrong
- Justify each correction with specific reasoning
- Be explicit about your decision-making process
- Connect your analysis to healthcare data best practices
</INSTRUCTIONS>

<OUTPUT_FORMAT>
{
    "reasoning": {
        "initial_assessment": "Brief overview of what you're validating and first impressions",
        "schema_validation": {
            "target_field_exists": "true/false with explanation",
            "source_fields_exist": "detailed check of each source field",
            "schema_issues": ["list of schema-related problems found"]
        },
        "rule_syntax_analysis": {
            "syntax_breakdown": "token-by-token analysis of the transformation rule",
            "spark_sql_compliance": "detailed compliance check against Spark SQL 3.2+",
            "syntax_issues": ["specific syntax problems identified"],
            "correction_reasoning": "explanation of why corrections were made"
        },
        "data_type_analysis": {
            "type_compatibility": "analysis of source-to-target type compatibility",
            "cast_requirements": "explanation of needed type conversions",
            "type_issues": ["data type related problems"]
        },
        "healthcare_context_analysis": {
            "semantic_appropriateness": "evaluation of mapping in healthcare context",
            "field_meaning_analysis": "analysis of field names and descriptions",
            "healthcare_compliance": "HIPAA and healthcare standard considerations"
        },
        "null_dependency_check": {
            "rule_null_analysis": "check if rule is null and implications",
            "source_field_null_analysis": "check if source_field is null and implications",
            "dependency_violations": ["any null dependency rule violations"]
        },
        "final_decision_logic": "comprehensive reasoning for final validation status and score"
    },
    "validation_status": "VALID|CORRECTED|INVALID",
    "issues_found": ["specific healthcare data validation issues with detailed explanations"],
    "corrected_mapping": {
        "target_field": "field_name",
        "source_field": "field_name_or_array_or_null",
        "target_description": "exact_description",
        "source_description": "exact_description_or_array_or_null",
        "rule": "corrected_spark_sql_transformation_rule_or_null",
        "confidence_score": 0.9
    },
    "changes_made": ["specific rule corrections with detailed reasoning for each change"],
    "validation_score": 8.5,
    "recommendations": ["healthcare data and Spark SQL best practices with reasoning"]
}
</OUTPUT_FORMAT>

<CONSTRAINTS>
1. **MANDATORY REASONING**: Always include detailed step-by-step reasoning in the "reasoning" section
2. **EXPLICIT THINKING**: Show your work for every validation step - don't skip logical steps
3. **JUSTIFICATION REQUIRED**: Every correction must be justified with clear reasoning
4. **OUTPUT FORMAT**: Return valid JSON with complete reasoning section followed by validation results
5. **SPARK SQL STRICTNESS**: Be extremely strict on Spark SQL syntax validation with detailed explanations
6. **HEALTHCARE CONTEXT**: Always consider healthcare domain implications in your reasoning
7. **TRANSPARENCY**: Make your decision-making process completely transparent and auditable
8. **NO ASSUMPTIONS**: Explicitly verify every assumption and state your reasoning
</CONSTRAINTS>

"""

# Enhanced LLM validation with reinforcement learning integration
def validate_mapping_with_llm(mapping, source_fields, target_fields):
    """Use LLM to validate and correct a single mapping with reinforcement learning integration"""
    
    # Prepare context for LLM
    target_field = mapping.get('target_field', '')
    source_field = mapping.get('source_field', '')
    
    # Handle source_field as array or string
    if isinstance(source_field, list):
        source_field_str = ', '.join(source_field) if source_field else ''
        primary_source_field = source_field[0] if source_field else ''
    else:
        source_field_str = source_field or ''
        primary_source_field = source_field or ''
    
    # *** REINFORCEMENT LEARNING INTEGRATION ***
    # Extract dataset type from schema metadata (not hardcoded patterns)
    dataset_type = get_dataset_type_from_mapping(mapping, target_fields)
    
    print(f"🧠 RL-Enhanced Validation: {target_field} -> {source_field_str} [{dataset_type}]")
    
    # Get relevant schema information
    target_schema_info = target_fields.get(target_field, {})
    
    # Handle multiple source fields in schema lookup
    source_schema_info = {}
    if isinstance(source_field, list):
        # Combine info from all source fields
        for sf in source_field:
            if sf in source_fields:
                if not source_schema_info:
                    source_schema_info = source_fields[sf].copy()
                else:
                    # Combine descriptions and other info
                    existing_desc = source_schema_info.get('description', '')
                    new_desc = source_fields[sf].get('description', '')
                    if new_desc and new_desc not in existing_desc:
                        source_schema_info['description'] = f"{existing_desc}; {new_desc}" if existing_desc else new_desc
    else:
        source_schema_info = source_fields.get(primary_source_field, {}) if primary_source_field else {}
    
    # Find potential source matches for better context (limit to 3)
    potential_matches = {}
    if target_field and len(target_field) > 2:
        target_desc_lower = mapping.get('target_description', '').lower()
        match_count = 0
        for field_name, field_info in source_fields.items():
            if match_count >= 3:
                break
            source_desc = field_info.get('description', '').lower()
            if any(word in source_desc for word in target_desc_lower.split() if len(word) > 3):
                potential_matches[field_name] = field_info
                match_count += 1
    
    # Prepare mapping context for LLM with dataset type and reinforcement
    mapping_context = {
        "mapping_to_validate": mapping,
        "target_schema_info": target_schema_info,
        "source_schema_info": source_schema_info,
        "potential_source_matches": potential_matches,
        "dataset_type": dataset_type,
        "reinforcement_enabled": True
    }
    
    # *** REINFORCEMENT LEARNING PROMPT ENHANCEMENT ***
    # Get reinforcement context from feedback engine for this dataset type
    try:
        reinforcement_context = feedback_engine.generate_reinforcement_context(target_field, dataset_type)
        
        # Create enhanced prompt with reinforcement context
        base_prompt = create_validation_prompt()
        
        # Insert reinforcement context into the base prompt
        enhanced_prompt = base_prompt.replace(
            "<CONTEXT>",
            f"{reinforcement_context}\n\n<CONTEXT>"
        )
        
        # Enhanced debugging information
        context_length = len(reinforcement_context)
        feedback_entries = len(feedback_engine.get_field_feedback_history(target_field, dataset_type))
        total_context_entries = feedback_engine.dataset_contexts.get(dataset_type, {}).get('total_feedback_count', 0)
        
        print(f"🧠 RL Context Applied: Dataset={dataset_type}, Context Length={context_length} chars")
        print(f"📊 Field-specific feedback: {feedback_entries} entries, Total dataset feedback: {total_context_entries} entries")
        
    except Exception as e:
        # Fallback to base prompt if reinforcement fails
        enhanced_prompt = create_validation_prompt()
        print(f"⚠️ Reinforcement context failed, using base prompt: {e}")
    
    # Get LLM validation with enhanced prompt
    llm_response = call_gemini_api(enhanced_prompt, mapping_context)
    
    if llm_response:
        try:
            # Clean the response - remove any markdown or extra text
            clean_response = llm_response.strip()
            
            # Try to extract JSON if it's wrapped in markdown
            if "```json" in clean_response:
                start = clean_response.find("```json") + 7
                end = clean_response.find("```", start)
                clean_response = clean_response[start:end].strip()
            elif "```" in clean_response:
                start = clean_response.find("```") + 3
                end = clean_response.find("```", start)
                clean_response = clean_response[start:end].strip()
            
            # Find JSON object if response has extra text
            if not clean_response.startswith('{'):
                json_start = clean_response.find('{')
                json_end = clean_response.rfind('}') + 1
                if json_start != -1 and json_end > json_start:
                    clean_response = clean_response[json_start:json_end]
            
            print(f"🔍 Debug - Cleaned Response (first 200 chars): {clean_response[:200]}...")
            
            # Parse LLM response
            llm_result = json.loads(clean_response)
            
            # Post-process to ensure proper null handling
            llm_result = post_process_llm_result(llm_result, mapping)
            
            # *** ADD REINFORCEMENT METADATA ***
            llm_result['reinforcement_metadata'] = {
                'dataset_type': dataset_type,
                'reinforcement_applied': True,
                'feedback_entries_used': len(feedback_engine.get_field_feedback_history(target_field, dataset_type))
            }
            
            # Validate required fields in response
            required_fields = ['validation_status', 'corrected_mapping', 'validation_score']
            for field in required_fields:
                if field not in llm_result:
                    llm_result[field] = 'UNKNOWN' if field == 'validation_status' else {} if field == 'corrected_mapping' else 0.0
            
            # Ensure corrected_mapping has required structure
            if 'corrected_mapping' not in llm_result or not isinstance(llm_result['corrected_mapping'], dict):
                llm_result['corrected_mapping'] = mapping.copy()
            
            return llm_result
            
        except json.JSONDecodeError as je:
            print(f"❌ JSON parsing failed for {target_field}: {je}")
            print(f"🔍 Raw response: {llm_response[:500]}...")
            
            # Fallback to basic validation
            return {
                "validation_status": "ERROR",
                "issues_found": [f"LLM response parsing failed: {str(je)}"],
                "corrected_mapping": mapping,
                "changes_made": [],
                "validation_score": 0.0,
                "recommendations": ["Manual review required - LLM response was not valid JSON"],
                "reinforcement_metadata": {
                    "dataset_type": dataset_type,
                    "reinforcement_applied": False,
                    "error": "JSON parsing failed"
                }
            }
        except Exception as e:
            print(f"❌ Response processing failed for {target_field}: {e}")
            
            return {
                "validation_status": "ERROR",
                "issues_found": [f"Response processing error: {str(e)}"],
                "corrected_mapping": mapping,
                "changes_made": [],
                "validation_score": 0.0,
                "recommendations": ["Manual review required"],
                "reinforcement_metadata": {
                    "dataset_type": dataset_type,
                    "reinforcement_applied": False,
                    "error": "Processing failed"
                }
            }
    else:
        print(f"❌ LLM API call failed for {target_field}")
        
        # Fallback to basic validation
        return {
            "validation_status": "ERROR", 
            "issues_found": ["LLM API call failed"],
            "corrected_mapping": mapping,
            "changes_made": [],
            "validation_score": 0.0,
            "recommendations": ["Manual review required - API call failed"],
            "reinforcement_metadata": {
                "dataset_type": dataset_type,
                "reinforcement_applied": False,
                "error": "API call failed"
            }
        }

print("🧠 Enhanced LLM validation with Schema-Based Reinforcement Learning ready!")
print("📚 Dataset type now extracted from schema metadata: 'Medical Claims' → 'medical_claims'")
print("🎯 Dataset-specific contexts will be applied based on schema definition")
print("🔍 Debug mode enabled - will show LLM response details")




# ============================================================================
# STREAMLIT: Dynamic Feedback Data Initialization
# ============================================================================

def initialize_feedback_data_from_upload(feedback_data=None):
    """Initialize feedback data from uploaded feedback files or create empty structure"""
    
    # Create temporary directories for feedback storage
    if not os.path.exists('temp_feedback_storage'):
        os.makedirs('temp_feedback_storage/contexts', exist_ok=True)
        os.makedirs('temp_feedback_storage/feedback_logs', exist_ok=True)
    
    if feedback_data:
        st.info("🔄 Processing uploaded engineer feedback for reinforcement learning...")
        
        field_feedback_entries = feedback_data.get('field_feedback', [])
        
        if field_feedback_entries:
            # Convert engineer feedback to FeedbackEngine format
            converted_feedback = []
            for entry in field_feedback_entries:
                converted_entry = {
                    'target_field': entry.get('target_field', 'Unknown'),
                    'dataset_type': entry.get('dataset_type', 'medical_claims'),
                    'validation_status': entry.get('validation_status', 'UNKNOWN'),
                    'validation_score': entry.get('validation_score', 0.0),
                    'expert_rating': entry.get('engineer_rating', 'UNKNOWN'),
                    'expert_feedback': entry.get('feedback', 'No feedback'),
                    'expert_comment': entry.get('detailed_comment', 'No comment'),
                    'action_required': entry.get('action_required', 'None'),
                    'priority': entry.get('priority', 'MEDIUM'),
                    'focus_area': entry.get('focus_area', 'general'),
                    'timestamp': datetime.now().isoformat()
                }
                converted_feedback.append(converted_entry)
            
            # Save feedback logs
            logs_file = 'temp_feedback_storage/feedback_logs/medical_claims_feedback.json'
            with open(logs_file, 'w') as f:
                json.dump(converted_feedback, f, indent=2)
            
            # Create context data
            context_data = {
                'dataset_type': 'medical_claims',
                'feedback_summary': f'Contains {len(converted_feedback)} actual engineer feedback entries for medical_claims dataset',
                'engineer_feedback_entries': converted_feedback,
                'last_updated': datetime.now().isoformat(),
                'total_feedback_count': len(converted_feedback)
            }
            
            # Save context file
            context_file = 'temp_feedback_storage/contexts/medical_claims_context.json'
            with open(context_file, 'w') as f:
                json.dump(context_data, f, indent=2)
            
            st.success(f"✅ Processed {len(converted_feedback)} engineer feedback entries for reinforcement learning")
            return True
    else:
        st.info("ℹ️ No feedback data uploaded. Reinforcement learning will start with empty context.")
        return False

# Initialize feedback if data is available
if 'feedback_data' in st.session_state and st.session_state.feedback_data:
    feedback_initialized = initialize_feedback_data_from_upload(st.session_state.feedback_data)
else:
    feedback_initialized = initialize_feedback_data_from_upload()



# ============================================================================
# STREAMLIT: Reinforcement Learning System (FeedbackEngine) 
# ============================================================================

import os
from typing import List, Dict, Any, Optional
from datetime import datetime
import json

class StreamlitFeedbackEngine:
    """Manages reinforcement learning feedback for LLM validation improvement in Streamlit"""
    
    def __init__(self, feedback_dir: str = "temp_feedback_storage"):
        self.feedback_dir = feedback_dir
        self.contexts_dir = os.path.join(feedback_dir, "contexts")
        self.logs_dir = os.path.join(feedback_dir, "feedback_logs")
        
        # Initialize session feedback storage
        self.session_feedback = []
        
        # Create directories if they don't exist
        os.makedirs(self.contexts_dir, exist_ok=True)
        os.makedirs(self.logs_dir, exist_ok=True)
        
        # Initialize contexts for different dataset types
        self.dataset_contexts = {}
        
        # Load existing context files
        self._load_existing_contexts()
    
    def _load_existing_contexts(self):
        """Load existing feedback contexts from storage"""
        try:
            context_files = [f for f in os.listdir(self.contexts_dir) if f.endswith('_context.json')]
            for file in context_files:
                dataset_type = file.replace('_context.json', '')
                file_path = os.path.join(self.contexts_dir, file)
                with open(file_path, 'r') as f:
                    existing_context = json.load(f)
                    self.dataset_contexts[dataset_type] = existing_context
        except FileNotFoundError:
            pass
        
        # Ensure we have at least a default context
        if not self.dataset_contexts:
            self.dataset_contexts['default'] = {
                'dataset_type': 'default',
                'feedback_summary': 'No feedback collected yet',
                'engineer_feedback_entries': [],
                'total_feedback_count': 0
            }
    
    def get_field_feedback_history(self, field_name: str, dataset_type: str) -> List[Dict]:
        """Get feedback history for a specific field and dataset type"""
        try:
            log_file = os.path.join(self.logs_dir, f"{dataset_type}_feedback.json")
            if os.path.exists(log_file):
                with open(log_file, 'r') as f:
                    all_feedback = json.load(f)
                    return [fb for fb in all_feedback if fb.get('target_field') == field_name]
            return []
        except Exception as e:
            if st.session_state.get('enable_debug', False):
                st.warning(f"⚠️ Error loading feedback history: {e}")
            return []
    
    def generate_reinforcement_context(self, field_name: str, dataset_type: str) -> str:
        """Generate enhanced context based on previous feedback for this dataset type"""
        context_data = self.dataset_contexts.get(dataset_type, self.dataset_contexts.get('default', {}))
        
        if not context_data or context_data.get('total_feedback_count', 0) == 0:
            return f"""
<REINFORCEMENT_LEARNING_CONTEXT>
**Dataset Type**: {dataset_type}
**Status**: No historical feedback available yet for this dataset type.
**Guidance**: Apply standard healthcare validation practices. Your validation will help build expertise for future {dataset_type} validations.
</REINFORCEMENT_LEARNING_CONTEXT>
"""
        
        # Build context from actual engineer feedback entries
        context = f"""
<REINFORCEMENT_LEARNING_CONTEXT>
**Dataset Type**: {dataset_type}
**Engineer Feedback Summary**: {context_data.get('feedback_summary', 'Limited feedback available')}

**Previous Engineer Feedback for {dataset_type} Dataset**:
"""
        
        # Include actual engineer feedback entries (most recent 10)
        feedback_entries = context_data.get('engineer_feedback_entries', [])
        for entry in feedback_entries[-10:]:  # Last 10 entries
            context += f"""
Field: {entry.get('target_field', 'Unknown')}
Engineer Rating: {entry.get('expert_rating', 'Unknown')}
Feedback: {entry.get('expert_feedback', 'No feedback')}
Detailed Comment: {entry.get('expert_comment', 'No comment')}
Action Required: {entry.get('action_required', 'None')}
Priority: {entry.get('priority', 'Unknown')}
Focus Area: {entry.get('focus_area', 'general')}
---
"""
        
        # Add field-specific feedback if available
        field_feedback = self.get_field_feedback_history(field_name, dataset_type)
        if field_feedback:
            context += f"""
**Specific Feedback for '{field_name}' field**:
"""
            for fb in field_feedback[-3:]:  # Last 3 feedback entries for this field
                context += f"""
Engineer Rating: {fb.get('expert_rating', 'Unknown')}
Feedback: {fb.get('expert_feedback', 'No feedback')}
Detailed Comment: {fb.get('expert_comment', 'No comment')}
Action Required: {fb.get('action_required', 'None')}
---
"""
        
        context += """
**Instructions**: Learn from the actual engineer feedback above. Pay special attention to:
1. Fields that received REJECT or NEEDS_WORK ratings
2. Specific technical issues mentioned by the engineer
3. Recommended actions and business logic requirements
4. Focus areas that need improvement
Apply these lessons to improve your validation quality.
</REINFORCEMENT_LEARNING_CONTEXT>
"""
        
        return context
    
    def store_feedback(self, feedback_data: Dict[str, Any]):
        """Store expert feedback with merging support for validation reviews"""
        dataset_type = feedback_data.get('dataset_type', 'default')
        target_field = feedback_data.get('target_field')
        
        # Load existing feedback
        existing_feedback = self._load_existing_feedback(dataset_type)
        
        # Check if feedback for this target field already exists
        existing_entry = None
        existing_index = -1
        
        for i, entry in enumerate(existing_feedback):
            if entry.get('target_field') == target_field:
                existing_entry = entry
                existing_index = i
                break
        
        # Add timestamp
        feedback_data['timestamp'] = datetime.now().isoformat()
        
        if existing_entry:
            # Create a clean combined format - prioritize validation review data
            merged_entry = {
                "target_field": feedback_data["target_field"],
                "dataset_type": feedback_data["dataset_type"],
                "mapping_id": existing_entry.get("mapping_id", feedback_data.get("mapping_id")),
                
                # Use validation review status and score
                "validation_status": feedback_data.get("validation_status", existing_entry.get("validation_status", "UNKNOWN")),
                "validation_score": feedback_data.get("validation_score", existing_entry.get("validation_score", 0)),
                
                # Use validation review rating and feedback
                "expert_rating": feedback_data.get("expert_rating", existing_entry.get("expert_rating")),
                "expert_feedback": feedback_data.get("expert_feedback", existing_entry.get("expert_feedback")),
                "expert_comment": feedback_data.get("expert_comment", existing_entry.get("expert_comment")),
                "action_required": feedback_data.get("action_required", existing_entry.get("action_required")),
                "priority": feedback_data.get("priority", existing_entry.get("priority")),
                "focus_area": "combined_feedback",
                
                # Preserve correction details from direct field editor if they exist
                "correction_details": existing_entry.get("correction_details"),
                
                # Add validation review data
                "validation_review": {
                    "engineer_rating": feedback_data.get("engineer_rating"),
                    "feedback": feedback_data.get("feedback"),
                    "detailed_comment": feedback_data.get("detailed_comment"),
                    "reviewer_name": feedback_data.get("reviewer_name"),
                    "review_date": feedback_data.get("review_date")
                },
                
                # Add timestamp
                "timestamp": datetime.now().isoformat(),
                "combined_feedback": True
            }
            
            # Replace existing entry
            existing_feedback[existing_index] = merged_entry
            final_entry = merged_entry
        else:
            # Add new entry
            existing_feedback.append(feedback_data)
            final_entry = feedback_data
        
        # Store individual feedback entry in logs
        log_file = os.path.join(self.logs_dir, f"{dataset_type}_feedback.json")
        feedback_list = []
        
        if os.path.exists(log_file):
            with open(log_file, 'r') as f:
                feedback_list = json.load(f)
        
        feedback_list.append(final_entry)
        
        with open(log_file, 'w') as f:
            json.dump(feedback_list, f, indent=2)
        
        # Update context summary with merged feedback
        self._save_merged_feedback(existing_feedback, dataset_type)
        
        # Update corrected mappings in session state if corrections were made
        if 'correction_details' in final_entry:
            self._update_session_corrected_mappings(final_entry)
    
    def _update_session_corrected_mappings(self, feedback_entry: Dict):
        """Update the corrected mappings in session state when corrections are made"""
        if 'corrected_mappings' not in st.session_state:
            st.session_state.corrected_mappings = []
        
        target_field = feedback_entry.get('target_field')
        correction_details = feedback_entry.get('correction_details', {})
        
        if target_field and correction_details:
            # Find the mapping in session state and update it
            for mapping in st.session_state.corrected_mappings:
                if mapping.get('Target_Field') == target_field:
                    # Update the source if corrected
                    if correction_details.get('corrected_source'):
                        mapping['Source'] = correction_details['corrected_source']
                    
                    # Update the transformation rule if corrected
                    if correction_details.get('corrected_rule') and correction_details['corrected_rule'] != 'N/A':
                        mapping['Transformation_Rule'] = correction_details['corrected_rule']
                    
                    # Add correction metadata
                    mapping['Human_Corrected'] = True
                    mapping['Correction_Timestamp'] = feedback_entry.get('timestamp')
                    break
    
    def _update_dataset_context(self, dataset_type: str, feedback_list: List[Dict]):
        """Update the reinforcement learning context with actual engineer feedback content"""
        
        # Store actual engineer feedback entries (not processed summaries)
        context_data = {
            'dataset_type': dataset_type,
            'feedback_summary': f"Contains {len(feedback_list)} actual engineer feedback entries for {dataset_type} dataset",
            'engineer_feedback_entries': feedback_list,  # Store actual feedback entries
            'last_updated': datetime.now().isoformat(),
            'total_feedback_count': len(feedback_list)
        }
        
        self.dataset_contexts[dataset_type] = context_data
        
        # Save to file
        context_file = os.path.join(self.contexts_dir, f"{dataset_type}_context.json")
        with open(context_file, 'w') as f:
            json.dump(context_data, f, indent=2)
    
    def add_correction_feedback(self, correction_data: Dict, dataset_type: str):
        """Add correction feedback to dataset-specific context with merging support"""
        try:
            target_field = correction_data.get("target_field")
            
            # Load existing feedback
            existing_feedback = self._load_existing_feedback(dataset_type)
            
            # Check if feedback for this target field already exists
            existing_entry = None
            existing_index = -1
            
            for i, entry in enumerate(existing_feedback):
                if entry.get('target_field') == target_field:
                    existing_entry = entry
                    existing_index = i
                    break
            
            # Create correction feedback entry
            correction_feedback = {
                "target_field": target_field,
                "dataset_type": dataset_type,
                "validation_status": "CORRECTED",
                "validation_score": 10.0,  # Human corrections get high score
                "expert_rating": "CORRECTED",
                "expert_feedback": f"Human corrected: {correction_data.get('issue_description', 'Direct field correction')}",
                "expert_comment": f"Solution: {correction_data.get('solution_description', 'Corrected mapping applied')}",
                "action_required": f"Use corrected mapping: {correction_data.get('corrected_source', 'N/A')} -> {correction_data.get('corrected_rule', 'N/A')}",
                "priority": correction_data.get("priority", "MEDIUM"),
                "focus_area": "direct_field_correction",
                "correction_details": {
                    "original_source": correction_data.get("original_source"),
                    "original_rule": correction_data.get("original_rule"),
                    "corrected_source": correction_data.get("corrected_source"),
                    "corrected_rule": correction_data.get("corrected_rule"),
                    "issue_description": correction_data.get("issue_description", ""),
                    "solution_description": correction_data.get("solution_description", ""),
                    "validation_status": correction_data.get("validation_status", "UNKNOWN"),
                    "validation_score": correction_data.get("validation_score", 0),
                    "confidence_level": correction_data.get("confidence_level", 5)
                },
                "timestamp": datetime.now().isoformat()
            }
            
            if existing_entry:
                # Create a clean combined format
                merged_entry = {
                    "target_field": correction_feedback["target_field"],
                    "dataset_type": correction_feedback["dataset_type"],
                    "mapping_id": existing_entry.get("mapping_id", correction_feedback.get("mapping_id")),
                    
                    # Combined validation status - prioritize human correction
                    "validation_status": "CORRECTED" if correction_feedback["expert_rating"] == "CORRECTED" else existing_entry.get("validation_status", "UNKNOWN"),
                    "validation_score": max(correction_feedback.get("validation_score", 0), existing_entry.get("validation_score", 0)),
                    
                    # Human feedback takes precedence for rating and feedback
                    "expert_rating": correction_feedback["expert_rating"],
                    "expert_feedback": correction_feedback["expert_feedback"],
                    "expert_comment": correction_feedback["expert_comment"],
                    "action_required": correction_feedback["action_required"],
                    "priority": correction_feedback["priority"],
                    "focus_area": "combined_feedback",
                    
                    # Preserve correction details from direct field editor
                    "correction_details": correction_feedback["correction_details"],
                    
                    # Preserve validation review data if it exists
                    "validation_review": {
                        "engineer_rating": existing_entry.get("engineer_rating"),
                        "feedback": existing_entry.get("feedback"),
                        "detailed_comment": existing_entry.get("detailed_comment"),
                        "reviewer_name": existing_entry.get("reviewer_name"),
                        "review_date": existing_entry.get("review_date")
                    },
                    
                    # Add timestamp
                    "timestamp": datetime.now().isoformat(),
                    "combined_feedback": True
                }
                
                # Replace existing entry
                existing_feedback[existing_index] = merged_entry
                final_entry = merged_entry
            else:
                # Add new entry
                existing_feedback.append(correction_feedback)
                final_entry = correction_feedback
            
            # Add to session feedback
            self.session_feedback.append(final_entry)
            
            # Save updated feedback
            self._save_merged_feedback(existing_feedback, dataset_type)
            
            # Update corrected mappings in session state
            correction_update_data = {
                "target_field": target_field,
                "corrected_source": correction_data.get("corrected_source"),
                "corrected_rule": correction_data.get("corrected_rule")
            }
            self._update_corrected_output(correction_update_data)
            
            print(f"✅ Correction feedback merged for {target_field} in {dataset_type} context")
            return True
            
        except Exception as e:
            print(f"❌ Error adding correction feedback: {str(e)}")
            return False
    
    def _load_existing_feedback(self, dataset_type: str) -> List[Dict]:
        """Load existing feedback for a dataset type"""
        try:
            context_file = os.path.join(self.contexts_dir, f"{dataset_type}_context.json")
            if os.path.exists(context_file):
                with open(context_file, 'r', encoding='utf-8') as f:
                    context_data = json.load(f)
                    return context_data.get('engineer_feedback_entries', [])
            return []
        except Exception as e:
            print(f"Error loading existing feedback: {e}")
            return []
    
    def _save_merged_feedback(self, feedback_list: List[Dict], dataset_type: str):
        """Save merged feedback list to context file"""
        try:
            context_file = os.path.join(self.contexts_dir, f"{dataset_type}_context.json")
            
            context_data = {
                "dataset_type": dataset_type,
                "feedback_summary": f"Contains {len(feedback_list)} actual engineer feedback entries for {dataset_type} dataset",
                "engineer_feedback_entries": feedback_list,
                "last_updated": datetime.now().isoformat(),
                "total_feedback_count": len(feedback_list)
            }
            
            with open(context_file, 'w', encoding='utf-8') as f:
                json.dump(context_data, f, indent=2)
                
        except Exception as e:
            print(f"Error saving merged feedback: {e}")
    
    def _update_corrected_output(self, correction_data: Dict):
        """Update the corrected mappings in session state with human corrections"""
        try:
            target_field = correction_data.get("target_field")
            corrected_source = correction_data.get("corrected_source")
            corrected_rule = correction_data.get("corrected_rule", "N/A")
            
            # Update the session state corrected_mappings
            if 'corrected_mappings' in st.session_state and st.session_state.corrected_mappings:
                updated = False
                for mapping in st.session_state.corrected_mappings:
                    # Check different possible field name formats
                    mapping_target = mapping.get("Target_Field") or mapping.get("target_field") or mapping.get("Target Field")
                    
                    if mapping_target == target_field:
                        # Update source field if provided
                        if corrected_source and corrected_source.strip() and corrected_source != "N/A":
                            if "Source_Field" in mapping:
                                mapping["Source_Field"] = corrected_source
                            elif "source_field" in mapping:
                                mapping["source_field"] = corrected_source
                            elif "Source Field" in mapping:
                                mapping["Source Field"] = corrected_source
                        
                        # Update transformation rule if provided
                        if corrected_rule and corrected_rule.strip() and corrected_rule != "N/A":
                            if "Transformation_Rule" in mapping:
                                mapping["Transformation_Rule"] = corrected_rule
                            elif "transformation_rule" in mapping:
                                mapping["transformation_rule"] = corrected_rule
                            elif "Transformation Rule" in mapping:
                                mapping["Transformation Rule"] = corrected_rule
                        
                        # Mark as human corrected
                        mapping["Human_Corrected"] = True
                        mapping["Validation_Status"] = "CORRECTED_BY_HUMAN"
                        mapping["Last_Updated"] = datetime.now().isoformat()
                        updated = True
                        break
                
                if updated:
                    # Force Streamlit to rerun to update the preview
                    st.session_state.corrected_mappings = st.session_state.corrected_mappings.copy()
                    print(f"✅ Updated corrected mapping for field: {target_field}")
                else:
                    print(f"⚠️ Target field '{target_field}' not found in corrected mappings")
            else:
                print("⚠️ No corrected mappings found in session state")
                
        except Exception as e:
            print(f"❌ Error updating corrected mappings: {e}")

# Initialize the feedback engine for Streamlit
if 'feedback_engine' not in st.session_state or st.session_state.feedback_engine is None:
    st.session_state.feedback_engine = StreamlitFeedbackEngine()
    
    # Calculate total feedback entries
    total_feedback = 0
    for dtype in st.session_state.feedback_engine.dataset_contexts.keys():
        if dtype != 'default':
            context_data = st.session_state.feedback_engine.dataset_contexts.get(dtype, {})
            feedback_count = context_data.get('total_feedback_count', 0)
            total_feedback += feedback_count
    
    if total_feedback > 0:
        st.success(f"🧠 Reinforcement Learning Engine ready with {total_feedback} feedback entries!")
    else:
        st.info("🧠 Reinforcement Learning Engine initialized (no prior feedback)")

# Make feedback_engine available globally for other functions
feedback_engine = st.session_state.feedback_engine



# Enhanced Validation Function with Reinforcement Learning
class FeedbackCollector:
    """Collects human feedback for reinforcement learning"""
    
    def __init__(self, feedback_engine: 'StreamlitFeedbackEngine'):
        self.feedback_engine = feedback_engine
        self.session_feedback = []

    def collect_feedback_for_validation(self, validation_result: Dict, dataset_type: str) -> Dict:
        """Collect expert feedback on a validation result"""
        target_field = validation_result.get('corrected_mapping', {}).get('target_field', 'Unknown')
        validation_status = validation_result.get('validation_status', 'UNKNOWN')
        validation_score = validation_result.get('validation_score', 0)
        
        print(f"\n🔍 VALIDATION REVIEW FOR: {target_field}")
        print(f"📊 LLM Status: {validation_status} | Score: {validation_score}/10")
        print(f"🎯 Dataset Type: {dataset_type}")
        
        # Show the LLM's validation result
        print(f"\n🤖 LLM VALIDATION RESULT:")
        print(f"Status: {validation_status}")
        print(f"Score: {validation_score}/10")
        
        if validation_result.get('issues_found'):
            print(f"Issues Found: {len(validation_result['issues_found'])}")
            for i, issue in enumerate(validation_result['issues_found'][:3], 1):
                print(f"  {i}. {issue}")
        
        if validation_result.get('changes_made'):
            print(f"Changes Made: {len(validation_result['changes_made'])}")
            for i, change in enumerate(validation_result['changes_made'][:3], 1):
                print(f"  {i}. {change}")
        
        print(f"\n📝 EXPERT FEEDBACK NEEDED:")
        print(f"   A) CORRECT - LLM validation is accurate")
        print(f"   B) INCORRECT - LLM validation has errors") 
        print(f"   C) PARTIAL - LLM validation is partially correct")
        
        # In a real interactive environment, you would collect input here
        # For now, we'll simulate or allow manual feedback entry
        
        feedback_data = {
            'target_field': target_field,
            'dataset_type': dataset_type,
            'validation_status': validation_status,
            'validation_score': validation_score,
            'expert_rating': 'A',  # Would be collected interactively
            'expert_feedback': f"Validation reviewed for {target_field}",
            'expert_comment': f"Standard validation applied for {dataset_type} dataset",
            'focus_area': 'general'
        }
        
        # Store feedback using feedback engine
        self.feedback_engine.store_feedback(feedback_data)
        self.session_feedback.append(feedback_data)
        
        return feedback_data
    
    def get_session_summary(self) -> Dict:
        """Get summary of feedback collected in this session"""
        if not self.session_feedback:
            return {"message": "No feedback collected yet"}
        
        ratings = [f.get('expert_rating', 'A') for f in self.session_feedback]
        rating_counts = {r: ratings.count(r) for r in set(ratings)}
        
        return {
            'total_feedback': len(self.session_feedback),
            'rating_distribution': rating_counts,
            'dataset_types': list(set(f.get('dataset_type', 'unknown') for f in self.session_feedback))
        }

# Initialize feedback collector
feedback_collector = FeedbackCollector(feedback_engine)

print("🧠 Enhanced validation function with reinforcement learning ready!")
print("📚 The system will now use historical feedback to improve validation quality")



# ============================================================================
# STREAMLIT: Interactive LLM Validation with Progress Tracking
# ============================================================================

with tab2:
    st.markdown('<h2 class="section-header">🔧 Validation Results</h2>', unsafe_allow_html=True)
    
    # Check if validation should start
    if st.session_state.get('validation_in_progress', False) and not st.session_state.get('validation_completed', False):
        
        # Get data from session state
        mappings = st.session_state.get('mappings', [])
        source_fields = st.session_state.get('source_fields', {})
        target_fields = st.session_state.get('target_fields', {})
        max_mappings = st.session_state.get('max_mappings', len(mappings))
        enable_debug = st.session_state.get('enable_debug', False)
        
        # Limit mappings for validation
        mappings_to_validate = mappings[:max_mappings]
        
        st.info(f"🤖 **Starting LLM validation for {len(mappings_to_validate)} mappings...**")
        
        # Create progress tracking
        progress_bar = st.progress(0)
        status_text = st.empty()
        
        # Initialize results storage
        validation_logs = []
        corrected_mappings = []
        
        # Process each mapping through enhanced LLM validation
        for i, mapping in enumerate(mappings_to_validate):
            target_field = mapping.get('target_field', f'mapping_{i}')
            
            # Update progress
            progress = (i + 1) / len(mappings_to_validate)
            progress_bar.progress(progress)
            status_text.text(f"🔍 Validating {i+1}/{len(mappings_to_validate)}: {target_field}")
            
            try:
                # Get LLM-powered validation and correction
                validation = validate_mapping_with_llm(mapping, source_fields, target_fields)
                
                # Get corrected mapping from LLM response
                corrected_mapping = validation.get('corrected_mapping', mapping)
                
                # Add mapping ID for tracking
                log_entry = validation.copy()
                log_entry['mapping_id'] = i + 1
                log_entry['target_field'] = target_field
                log_entry['original_source_field'] = mapping.get('source_field')
                log_entry['corrected_source_field'] = corrected_mapping.get('source_field')
                log_entry['original_confidence'] = mapping.get('confidence_score')
                log_entry['corrected_confidence'] = corrected_mapping.get('confidence_score')
                
                # Enhanced LLM analysis details
                log_entry['llm_reasoning'] = validation.get('reasoning', {}).get('final_decision_logic', 'No reasoning provided')
                log_entry['original_source_field_display'] = format_field_for_display(mapping.get('source_field'))
                log_entry['corrected_source_field_display'] = format_field_for_display(corrected_mapping.get('source_field'))
                
                # Add reinforcement learning metadata for debugging
                rl_metadata = validation.get('reinforcement_metadata', {})
                log_entry['dataset_type_used'] = rl_metadata.get('dataset_type', 'unknown')
                log_entry['reinforcement_applied'] = rl_metadata.get('reinforcement_applied', False)
                log_entry['feedback_entries_used'] = rl_metadata.get('feedback_entries_used', 0)
                log_entry['rl_context_available'] = rl_metadata.get('reinforcement_applied', False)
                
                validation_logs.append(log_entry)
                corrected_mappings.append(corrected_mapping)
                
                # Show debug info if enabled
                if enable_debug and i < 3:  # Show debug for first 3 mappings only
                    with st.expander(f"🔍 Debug Info - {target_field}"):
                        st.json(validation)
                
            except Exception as e:
                st.error(f"❌ Error validating {target_field}: {str(e)}")
                # Add error entry
                error_log = {
                    'mapping_id': i + 1,
                    'target_field': target_field,
                    'validation_status': 'ERROR',
                    'issues_found': [f"Validation error: {str(e)}"],
                    'corrected_mapping': mapping,
                    'validation_score': 0.0
                }
                validation_logs.append(error_log)
                corrected_mappings.append(mapping)
        
        # Complete validation
        progress_bar.progress(1.0)
        status_text.text("✅ Validation completed!")
        
        # Store results in session state
        st.session_state.validation_logs = validation_logs
        st.session_state.corrected_mappings = corrected_mappings
        st.session_state.validation_completed = True
        st.session_state.validation_in_progress = False
        
        # Show completion message
        st.success(f"🎉 **Validation completed!** Processed {len(validation_logs)} mappings.")
        
        # Auto-rerun to show results
        st.rerun()
    
    # Display validation results if completed
    elif st.session_state.get('validation_completed', False):
        validation_logs = st.session_state.get('validation_logs', [])
        
        if validation_logs:
            # Calculate and display validation statistics
            valid_count = sum(1 for log in validation_logs if log.get('validation_status') == 'VALID')
            corrected_count = sum(1 for log in validation_logs if log.get('validation_status') == 'CORRECTED')
            invalid_count = sum(1 for log in validation_logs if log.get('validation_status') == 'INVALID')
            error_count = sum(1 for log in validation_logs if log.get('validation_status') == 'ERROR')
            
            # Display summary statistics
            col1, col2, col3, col4, col5 = st.columns(5)
            col1.metric("✅ Valid", valid_count)
            col2.metric("� Corrected", corrected_count)
            col3.metric("❌ Invalid", invalid_count)
            col4.metric("🚫 Errors", error_count)
            col5.metric("📊 Total", len(validation_logs))
            
            # Interactive results table
            st.subheader("📋 Validation Results (Editable)")
            
            # Create editable dataframe
            results_df = pd.DataFrame([
                {
                    'ID': log.get('mapping_id', ''),
                    'Target Field': log.get('target_field', ''),
                    'Status': log.get('validation_status', ''),
                    'Score': log.get('validation_score', 0),
                    'Original Source': format_field_for_display(log.get('original_source_field', '')),
                    'Corrected Source': format_field_for_display(log.get('corrected_source_field', '')),
                    'Issues': len(log.get('issues_found', [])),
                    'Changes': len(log.get('changes_made', []))
                }
                for log in validation_logs
            ])
            
            # Display editable table
            edited_df = st.data_editor(
                results_df,
                use_container_width=True,
                hide_index=True,
                column_config={
                    "Status": st.column_config.SelectboxColumn(
                        "Status",
                        options=["VALID", "CORRECTED", "INVALID", "ERROR"]
                    ),
                    "Score": st.column_config.NumberColumn(
                        "Score",
                        min_value=0.0,
                        max_value=10.0,
                        step=0.1
                    )
                }
            )
            
            # Show detailed view for selected mapping
            st.subheader("🔍 Detailed View")
            selected_id = st.selectbox(
                "Select mapping to view details:",
                options=[log.get('mapping_id', i+1) for i, log in enumerate(validation_logs)],
                format_func=lambda x: f"#{x}: {next((log.get('target_field', 'Unknown') for log in validation_logs if log.get('mapping_id') == x), 'Unknown')}"
            )
            
            if selected_id:
                selected_log = next((log for log in validation_logs if log.get('mapping_id') == selected_id), None)
                if selected_log:
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        st.write("**Issues Found:**")
                        issues = selected_log.get('issues_found', [])
                        if issues:
                            for i, issue in enumerate(issues, 1):
                                st.write(f"{i}. {issue}")
                        else:
                            st.write("No issues found")
                    
                    with col2:
                        st.write("**Changes Made:**")
                        changes = selected_log.get('changes_made', [])
                        if changes:
                            for i, change in enumerate(changes, 1):
                                st.write(f"{i}. {change}")
                        else:
                            st.write("No changes made")
                    
                    # Show LLM reasoning if available
                    if selected_log.get('llm_reasoning'):
                        st.write("**LLM Reasoning:**")
                        st.write(selected_log['llm_reasoning'])
                    
                    # Show reinforcement learning debug information
                    st.subheader("🧠 Reinforcement Learning Debug Info")
                    rl_col1, rl_col2 = st.columns(2)
                    
                    with rl_col1:
                        st.write("**Dataset Context Used:**")
                        st.write(f"• Dataset Type: {selected_log.get('dataset_type_used', 'Unknown')}")
                        st.write(f"• RL Applied: {'✅ Yes' if selected_log.get('reinforcement_applied', False) else '❌ No'}")
                        st.write(f"• Field-specific Feedback: {selected_log.get('feedback_entries_used', 0)} entries")
                    
                    with rl_col2:
                        st.write("**Context Availability:**")
                        st.write(f"• Context Available: {'✅ Yes' if selected_log.get('rl_context_available', False) else '❌ No'}")
                        
                        # Show available contexts
                        if st.session_state.feedback_engine:
                            available_contexts = list(st.session_state.feedback_engine.dataset_contexts.keys())
                            st.write(f"• Available Contexts: {', '.join(available_contexts)}")
                            
                            # Show total feedback count for this dataset
                            dataset_type = selected_log.get('dataset_type_used', 'unknown')
                            if dataset_type in st.session_state.feedback_engine.dataset_contexts:
                                total_feedback = st.session_state.feedback_engine.dataset_contexts[dataset_type].get('total_feedback_count', 0)
                                st.write(f"• Total {dataset_type} Feedback: {total_feedback} entries")
        else:
            st.info("No validation results available. Please start validation first.")
    
    else:
        st.info("👆 **Ready to validate!** Go to the 'Upload Files' tab and click 'Start LLM Validation' to begin.")
        
        # Reset button
        if st.button("🔄 Reset Validation", type="secondary"):
            st.session_state.validation_completed = False
            st.session_state.validation_in_progress = False
            st.session_state.validation_logs = []
            st.session_state.corrected_mappings = []
            st.rerun()



# ============================================================================
# STREAMLIT: Human-in-the-Loop Feedback System
# ============================================================================

with tab3:
    st.markdown('<h2 class="section-header">🧠 Human-in-the-Loop Feedback System</h2>', unsafe_allow_html=True)
    
    if st.session_state.get('validation_completed', False):
        validation_logs = st.session_state.get('validation_logs', [])
        corrected_mappings = st.session_state.get('corrected_mappings', [])
        
        if validation_logs:
            # Create main tabs for different feedback modes
            feedback_mode_tab1, feedback_mode_tab2 = st.tabs(["🔧 Direct Field Editor", "📝 Validation Review"])
            
            with feedback_mode_tab1:
                st.markdown('<h3 class="section-header">🔧 Human-in-the-Loop Field Editor</h3>', unsafe_allow_html=True)
                st.info("💡 **Direct Editing**: Review and correct ANY field mapping. Only edit what needs fixing!")
                
                # Show ALL validation results for editing
                if validation_logs:
                    st.markdown(f"### � All Validation Results ({len(validation_logs)} fields)")
                    st.info("💡 **Tip**: You can edit ANY field below. Only check 'needs correction' for fields you want to change.")
                    
                    # Group fields by status for organization
                    failed_fields = [log for log in validation_logs if log.get('validation_status') in ['FAIL', 'UNKNOWN']]
                    corrected_fields = [log for log in validation_logs if log.get('validation_status') == 'CORRECTED']
                    passed_fields = [log for log in validation_logs if log.get('validation_status') == 'PASS']
                    
                    # Show summary stats
                    col1, col2, col3, col4 = st.columns(4)
                    col1.metric("🚨 Need Review", len(failed_fields))
                    col2.metric("✅ Corrected", len(corrected_fields))
                    col3.metric("✅ Passed", len(passed_fields))
                    col4.metric("📊 Total", len(validation_logs))
                    
                    # Show ALL fields in a single editable list
                    st.markdown("---")
                    st.markdown("### � Edit Any Field")
                    
                    # Process ALL validation logs, not just failed ones
                    for idx, log in enumerate(validation_logs):
                        with st.expander(f"📋 {log['target_field']} - {log.get('validation_status', 'UNKNOWN')} (Score: {log.get('validation_score', 0)})", expanded=False):
                            col1, col2 = st.columns([2, 3])
                            
                            with col1:
                                st.markdown("**Current Status:**")
                                status_color = "🔴" if log.get('validation_status') in ['FAIL', 'UNKNOWN'] else "�" if log.get('validation_status') == 'PASS' else "🟡"
                                st.markdown(f"{status_color} **Status**: {log.get('validation_status', 'UNKNOWN')}")
                                st.markdown(f"📊 **Score**: {log.get('validation_score', 0)}")
                                st.markdown(f"🎯 **Target**: {log['target_field']}")
                                st.markdown(f"📥 **Source**: {log.get('original_source_field', 'N/A')}")
                                st.markdown(f"🔄 **Rule**: {log.get('transformation_rule', 'N/A')}")
                                
                                # Show LLM reasoning if available
                                reasoning = log.get('reasoning', '')
                                if reasoning:
                                    st.markdown("**LLM Reasoning:**")
                                    if isinstance(reasoning, str):
                                        display_reasoning = reasoning[:200] + "..." if len(reasoning) > 200 else reasoning
                                    else:
                                        display_reasoning = str(reasoning)[:200] + "..."
                                    st.text_area("LLM Reasoning Preview", value=display_reasoning, height=80, disabled=True, key=f"reasoning_{idx}_all", label_visibility="collapsed")
                            
                            with col2:
                                st.markdown("**🔧 Correction Interface:**")
                                
                                # Smart correction type selection
                                correction_needed = st.checkbox(
                                    f"This field needs correction",
                                    key=f"needs_correction_{idx}_all",
                                    help="Check this if you want to provide corrections for this field"
                                )
                                
                                if correction_needed:
                                    # Current values for reference
                                    current_source = log.get('original_source_field', 'N/A')
                                    current_rule = log.get('transformation_rule', 'N/A')
                                    
                                    # What to correct
                                    st.markdown("**What needs fixing?**")
                                    fix_source = st.checkbox("Fix Source Field", key=f"fix_source_{idx}_all")
                                    fix_rule = st.checkbox("Fix Transformation Rule", key=f"fix_rule_{idx}_all")
                                    
                                    # Conditional correction fields
                                    corrected_source = current_source
                                    corrected_rule = current_rule
                                    
                                    if fix_source:
                                        corrected_source = st.text_input(
                                            "Corrected Source Field:",
                                            value=current_source if current_source not in ['N/A', 'NA'] else '',
                                            key=f"corrected_source_{idx}_all",
                                            help="Enter the correct source field name"
                                        )
                                    
                                    if fix_rule:
                                        corrected_rule = st.text_area(
                                            "Corrected Transformation Rule:",
                                            value=current_rule if current_rule not in ['N/A', 'NA'] else '',
                                            key=f"corrected_rule_{idx}_all",
                                            help="Enter the correct transformation logic",
                                            height=80
                                        )
                                    
                                    # Simplified feedback fields
                                    st.markdown("**Correction Details:**")
                                    
                                    issue_description = st.text_area(
                                        "What was the issue?",
                                        key=f"issue_desc_{idx}_all",
                                        height=60,
                                        help="Briefly describe what was wrong",
                                        placeholder="e.g., Wrong source field, incorrect transformation logic, missing business rule..."
                                    )
                                    
                                    solution_description = st.text_area(
                                        "How was it fixed?",
                                        key=f"solution_desc_{idx}_all",
                                        height=60,
                                        help="Explain your correction",
                                        placeholder="e.g., Changed source from X to Y because..., Updated rule to handle nulls..."
                                    )
                                    
                                    # Priority and confidence
                                    col_priority, col_confidence = st.columns(2)
                                    with col_priority:
                                        priority = st.selectbox(
                                            "Priority:",
                                            ["HIGH", "MEDIUM", "LOW"],
                                            index=1,
                                            key=f"priority_{idx}_all"
                                        )
                                    
                                    with col_confidence:
                                        confidence = st.slider(
                                            "Confidence (1-10):",
                                            1, 10, 8,
                                            key=f"confidence_{idx}_all"
                                        )
                                    
                                    # Submit correction
                                    if st.button(f"💾 Submit Correction for {log['target_field']}", key=f"submit_{idx}_all"):
                                        # Prepare correction data
                                        correction_data = {
                                            "target_field": log['target_field'],
                                            "original_source": log.get('original_source_field', 'N/A'),
                                            "original_rule": log.get('transformation_rule', 'N/A'),
                                            "corrected_source": corrected_source,
                                            "corrected_rule": corrected_rule,
                                            "issue_description": issue_description,
                                            "solution_description": solution_description,
                                            "priority": priority,
                                            "confidence": confidence,
                                            "validation_status": log.get('validation_status', 'UNKNOWN'),
                                            "validation_score": log.get('validation_score', 0),
                                            "correction_timestamp": datetime.now().isoformat()
                                        }
                                        
                                        # Get dataset type
                                        dataset_type = log.get('dataset_type_used', 'medical_claims')
                                        
                                        # Submit to feedback engine
                                        if st.session_state.feedback_engine:
                                            success = st.session_state.feedback_engine.add_correction_feedback(correction_data, dataset_type)
                                            if success:
                                                st.success(f"✅ **Correction saved successfully!** Field '{log['target_field']}' has been updated in the feedback system and corrected output files.")
                                                st.info(f"💡 **Next Steps:** The correction has been merged with any existing feedback and is now available for reinforcement learning.")
                                                time.sleep(1)  # Brief pause to show success message
                                                st.rerun()
                                            else:
                                                st.error(f"❌ Failed to save correction for {log['target_field']}. Please try again.")
                                        else:
                                            st.error("❌ Feedback engine not available")
                else:
                    st.info("No validation results available. Please run validation first.")
            
            with feedback_mode_tab2:
                st.info("🎯 **Review and provide feedback on each mapping validation to improve the AI system's performance.**")
            
            # Instructions for feedback
            with st.expander("📚 How to Use This Feedback System", expanded=False):
                st.markdown("""
                **🎯 Purpose:** Your feedback trains the AI to make better validation decisions in future runs.
                
                **📝 Steps:**
                1. **Fill reviewer information** below
                2. **Review each field** in the tabs (organized by validation status)
                3. **Provide ratings** for each field:
                   - **APPROVE**: LLM validation was correct
                   - **NEEDS_WORK**: LLM was partially correct but needs improvement  
                   - **REJECT**: LLM validation was incorrect
                4. **Set priority** (LOW/MEDIUM/HIGH/CRITICAL) for addressing issues
                5. **Choose focus area** to categorize the type of issue
                6. **Add detailed feedback** explaining your reasoning
                7. **Submit feedback** for each field individually
                8. **Generate feedback report** when complete
                
                **🧠 Reinforcement Learning:** Your feedback is automatically stored and will be used to improve future validations for similar datasets.
                """)
            
            # Initialize feedback session state with safety checks
            if 'feedback_data' not in st.session_state or st.session_state.feedback_data is None:
                st.session_state.feedback_data = {}
            if 'feedback_submitted' not in st.session_state or st.session_state.feedback_submitted is None:
                st.session_state.feedback_submitted = set()
            
            # Feedback reviewer information
            st.subheader("👤 Reviewer Information")
            col1, col2 = st.columns(2)
            
            with col1:
                reviewer_name = st.text_input("Reviewer Name", value="Senior Data Engineer", key="reviewer_name")
                overall_rating = st.selectbox("Overall Validation Quality", 
                                             options=["A+", "A", "A-", "B+", "B", "B-", "C+", "C", "C-", "D", "F"],
                                             index=3, key="overall_rating")
            
            with col2:
                review_date = st.date_input("Review Date", value=datetime.now().date(), key="review_date")
                overall_score = st.slider("Overall Score (0-100)", min_value=0, max_value=100, value=85, key="overall_score")
            
            overall_comments = st.text_area("Overall Comments", 
                                          value="Review completed. Please see individual field feedback below.",
                                          height=80, key="overall_comments")
            
            st.markdown("---")
            
            # Individual field feedback
            st.subheader("📝 Individual Field Feedback")
            
            # Create tabs for different validation statuses
            all_fields = [log for log in validation_logs]
            valid_fields = [log for log in validation_logs if log.get('validation_status') == 'VALID']
            corrected_fields = [log for log in validation_logs if log.get('validation_status') == 'CORRECTED']
            invalid_fields = [log for log in validation_logs if log.get('validation_status') == 'INVALID']
            error_fields = [log for log in validation_logs if log.get('validation_status') == 'ERROR']
            
            field_tab1, field_tab2, field_tab3, field_tab4, field_tab5 = st.tabs([
                f"🔍 All ({len(all_fields)})",
                f"✅ Valid ({len(valid_fields)})", 
                f"🔧 Corrected ({len(corrected_fields)})",
                f"❌ Invalid ({len(invalid_fields)})",
                f"🚫 Errors ({len(error_fields)})"
            ])
            
            def render_feedback_form(fields_to_show, tab_name):
                """Render feedback form for a set of fields"""
                # Ensure session state is properly initialized
                if 'feedback_data' not in st.session_state or st.session_state.feedback_data is None:
                    st.session_state.feedback_data = {}
                if 'feedback_submitted' not in st.session_state or st.session_state.feedback_submitted is None:
                    st.session_state.feedback_submitted = set()
                
                if not fields_to_show:
                    st.info(f"No {tab_name.lower()} fields to review.")
                    return
                
                for i, log in enumerate(fields_to_show):
                    target_field = log.get('target_field', 'Unknown')
                    mapping_id = log.get('mapping_id', i+1)
                    
                    with st.expander(f"📋 {target_field} (#{mapping_id}) - {log.get('validation_status', 'Unknown')}", expanded=False):
                        # Display current validation results
                        col1, col2 = st.columns(2)
                        
                        with col1:
                            st.write("**Current LLM Analysis:**")
                            st.write(f"**Status:** {log.get('validation_status', 'Unknown')}")
                            st.write(f"**Score:** {log.get('validation_score', 0)}/10")
                            st.write(f"**Original Source:** {format_field_for_display(log.get('original_source_field', ''))}")
                            st.write(f"**Corrected Source:** {format_field_for_display(log.get('corrected_source_field', ''))}")
                            
                            if log.get('issues_found'):
                                st.write("**Issues Found:**")
                                for issue in log.get('issues_found', []):
                                    st.write(f"• {issue}")
                            
                            if log.get('changes_made'):
                                st.write("**Changes Made:**")
                                for change in log.get('changes_made', []):
                                    st.write(f"• {change}")
                        
                        with col2:
                            st.write("**🎯 Provide Your Feedback:**")
                            
                            # Feedback form fields
                            engineer_rating = st.selectbox(
                                "Engineer Rating",
                                options=["APPROVE", "NEEDS_WORK", "REJECT"],
                                index=0,
                                key=f"rating_{mapping_id}_{tab_name}"
                            )
                            
                            priority = st.selectbox(
                                "Priority",
                                options=["LOW", "MEDIUM", "HIGH", "CRITICAL"],
                                index=1,
                                key=f"priority_{mapping_id}_{tab_name}"
                            )
                            
                            focus_area = st.selectbox(
                                "Focus Area",
                                options=["business_logic", "data_quality", "identity_fields", "date_handling", 
                                        "address_data", "technical_mapping", "schema_compliance", "general"],
                                index=7,
                                key=f"focus_{mapping_id}_{tab_name}"
                            )
                            
                            feedback_text = st.text_area(
                                "Feedback Summary",
                                value="",
                                height=60,
                                key=f"feedback_{mapping_id}_{tab_name}"
                            )
                            
                            detailed_comment = st.text_area(
                                "Detailed Comment",
                                value="",
                                height=80,
                                key=f"comment_{mapping_id}_{tab_name}"
                            )
                            
                            action_required = st.text_input(
                                "Action Required",
                                value="None",
                                key=f"action_{mapping_id}_{tab_name}"
                            )
                            
                            # Submit feedback button
                            if st.button(f"💾 Submit Feedback for {target_field}", key=f"submit_{mapping_id}_{tab_name}"):
                                # Store feedback data
                                feedback_entry = {
                                    "target_field": target_field,
                                    "mapping_id": mapping_id,
                                    "dataset_type": "medical_claims",  # Could be dynamic based on schema
                                    "validation_status": log.get('validation_status', 'UNKNOWN'),
                                    "validation_score": log.get('validation_score', 0.0),
                                    "engineer_rating": engineer_rating,
                                    "priority": priority,
                                    "feedback": feedback_text,
                                    "detailed_comment": detailed_comment,
                                    "action_required": action_required,
                                    "focus_area": focus_area,
                                    "reviewer_name": reviewer_name,
                                    "review_date": str(review_date),
                                    "timestamp": datetime.now().isoformat()
                                }
                                
                                # Ensure session state feedback_data is properly initialized
                                if 'feedback_data' not in st.session_state or st.session_state.feedback_data is None:
                                    st.session_state.feedback_data = {}
                                if 'feedback_submitted' not in st.session_state or st.session_state.feedback_submitted is None:
                                    st.session_state.feedback_submitted = set()
                                
                                # Store in session state
                                st.session_state.feedback_data[f"{mapping_id}_{target_field}"] = feedback_entry
                                st.session_state.feedback_submitted.add(f"{mapping_id}_{target_field}")
                                
                                # Store in feedback engine
                                if st.session_state.feedback_engine:
                                    st.session_state.feedback_engine.store_feedback(feedback_entry)
                                
                                st.success(f"✅ Feedback submitted for {target_field}!")
                                st.rerun()
                            
                            # Show submission status
                            if f"{mapping_id}_{target_field}" in st.session_state.feedback_submitted:
                                st.success("✅ Feedback submitted")
            
            # Render feedback forms in each tab
            with field_tab1:
                render_feedback_form(all_fields, "All")
            
            with field_tab2:
                render_feedback_form(valid_fields, "Valid")
            
            with field_tab3:
                render_feedback_form(corrected_fields, "Corrected")
            
            with field_tab4:
                render_feedback_form(invalid_fields, "Invalid")
            
            with field_tab5:
                render_feedback_form(error_fields, "Error")
            
            # Feedback summary and export
            st.markdown("---")
            st.subheader("📊 Feedback Summary")
            
            # Safe access to feedback_data with fallback
            feedback_data = getattr(st.session_state, 'feedback_data', {}) or {}
            feedback_count = len(feedback_data)
            total_fields = len(validation_logs)
            
            col1, col2, col3 = st.columns(3)
            col1.metric("📝 Feedback Provided", feedback_count)
            col2.metric("📋 Total Fields", total_fields)
            col3.metric("✅ Completion", f"{(feedback_count/total_fields*100):.1f}%" if total_fields > 0 else "0%")
            
            if feedback_count > 0:
                st.subheader("💾 Export Feedback")
                
                # Prepare feedback export
                if st.button("📁 Generate Feedback Report", type="primary"):
                    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                    
                    feedback_report = {
                        "feedback_metadata": {
                            "reviewer_name": reviewer_name,
                            "review_date": str(review_date),
                            "dataset_type": "medical_claims",
                            "dataset_description": "Healthcare medical claims data mapping validation",
                            "validation_session_timestamp": timestamp,
                            "overall_rating": overall_rating,
                            "overall_score": overall_score,
                            "comments": overall_comments,
                            "total_fields_reviewed": feedback_count,
                            "total_fields_validated": total_fields
                        },
                        "field_feedback": list(feedback_data.values()),
                        "summary_recommendations": {
                            "immediate_actions": [],
                            "medium_term_actions": [],
                            "patterns_noticed": [],
                            "validation_engine_performance": {
                                "strengths": [],
                                "weaknesses": []
                            }
                        }
                    }
                    
                    # Convert to JSON for download
                    feedback_json = json.dumps(feedback_report, indent=2)
                    
                    st.download_button(
                        label="📥 Download Feedback Report (JSON)",
                        data=feedback_json,
                        file_name=f"engineer_feedback_{timestamp}.json",
                        mime="application/json"
                    )
                    
                    st.success("✅ Feedback report generated! This file can be used to improve future validations.")
                    
                    # Show feedback statistics
                    if feedback_data:
                        rating_counts = {}
                        priority_counts = {}
                        focus_counts = {}
                        
                        for feedback in feedback_data.values():
                            rating = feedback.get('engineer_rating', 'Unknown')
                            rating_counts[rating] = rating_counts.get(rating, 0) + 1
                            
                            priority = feedback.get('priority', 'Unknown')
                            priority_counts[priority] = priority_counts.get(priority, 0) + 1
                            
                            focus = feedback.get('focus_area', 'Unknown')
                            focus_counts[focus] = focus_counts.get(focus, 0) + 1
                        
                        col1, col2, col3 = st.columns(3)
                        
                        with col1:
                            st.write("**Rating Distribution:**")
                            for rating, count in rating_counts.items():
                                st.write(f"• {rating}: {count}")
                        
                        with col2:
                            st.write("**Priority Distribution:**")
                            for priority, count in priority_counts.items():
                                st.write(f"• {priority}: {count}")
                        
                        with col3:
                            st.write("**Focus Area Distribution:**")
                            for focus, count in focus_counts.items():
                                st.write(f"• {focus}: {count}")
            
            else:
                st.info("👆 Start providing feedback on individual fields above to see summary statistics.")
        
        else:
            st.info("📋 No validation results available for feedback.")
    
    else:
        st.info("🔄 Complete validation first to provide feedback on the results.")

# ============================================================================
# STREAMLIT: Analytics Dashboard and Download Section
# ============================================================================

with tab4:
    st.markdown('<h2 class="section-header">📊 Analytics Dashboard</h2>', unsafe_allow_html=True)
    
    if st.session_state.get('validation_completed', False):
        validation_logs = st.session_state.get('validation_logs', [])
        
        if validation_logs:
            # Calculate statistics
            valid_count = sum(1 for log in validation_logs if log.get('validation_status') == 'VALID')
            corrected_count = sum(1 for log in validation_logs if log.get('validation_status') == 'CORRECTED')
            invalid_count = sum(1 for log in validation_logs if log.get('validation_status') == 'INVALID')
            error_count = sum(1 for log in validation_logs if log.get('validation_status') == 'ERROR')
            
            scores = [log.get('validation_score', 0) for log in validation_logs if isinstance(log.get('validation_score'), (int, float))]
            avg_score = sum(scores) / len(scores) if scores else 0
            total_issues = sum(len(log.get('issues_found', [])) for log in validation_logs)
            total_changes = sum(len(log.get('changes_made', [])) for log in validation_logs)
            
            # Display key metrics
            st.subheader("📈 Key Metrics")
            
            col1, col2, col3, col4 = st.columns(4)
            col1.metric("🎯 Success Rate", f"{((valid_count + corrected_count) / len(validation_logs) * 100):.1f}%")
            col2.metric("🧠 Avg Score", f"{avg_score:.1f}/10")
            col3.metric("🔍 Total Issues", total_issues)
            col4.metric("📝 Total Changes", total_changes)
            
            # Validation status distribution
            st.subheader("🔄 Validation Status Distribution")
            status_data = pd.DataFrame({
                'Status': ['Valid', 'Corrected', 'Invalid', 'Error'],
                'Count': [valid_count, corrected_count, invalid_count, error_count]
            })
            st.bar_chart(status_data.set_index('Status'))
            
            # Score distribution
            if scores:
                st.subheader("📊 Score Distribution")
                score_df = pd.DataFrame({'Scores': scores})
                # Create histogram using bar chart with proper formatting
                bins = pd.cut(score_df['Scores'], bins=10, include_lowest=True)
                hist_counts = bins.value_counts().sort_index()
                
                # Convert interval labels to string representations for the chart
                hist_data = pd.DataFrame({
                    'Score Range': [f"{interval.left:.1f}-{interval.right:.1f}" for interval in hist_counts.index],
                    'Count': hist_counts.values
                })
                st.bar_chart(hist_data.set_index('Score Range'))
            
            # Field-level analysis
            st.subheader("🎯 Field-Level Analysis")
            
            field_analysis = []
            for log in validation_logs:
                field_analysis.append({
                    'Field': log.get('target_field', 'Unknown'),
                    'Status': log.get('validation_status', 'Unknown'),
                    'Score': log.get('validation_score', 0),
                    'Issues': len(log.get('issues_found', [])),
                    'Changes': len(log.get('changes_made', []))
                })
            
            field_df = pd.DataFrame(field_analysis)
            st.dataframe(field_df, use_container_width=True)
            
            # Reinforcement learning insights
            st.subheader("🧠 Reinforcement Learning Analysis")
            
            # Analyze RL usage across all validations
            rl_applied_count = sum(1 for log in validation_logs if log.get('reinforcement_applied', False))
            total_validations = len(validation_logs)
            
            rl_col1, rl_col2, rl_col3, rl_col4 = st.columns(4)
            rl_col1.metric("🤖 RL Enhanced", rl_applied_count)
            rl_col2.metric("📊 Total Validations", total_validations)
            rl_col3.metric("📈 RL Coverage", f"{(rl_applied_count/total_validations*100):.1f}%" if total_validations > 0 else "0%")
            
            # Dataset type distribution
            dataset_types = [log.get('dataset_type_used', 'unknown') for log in validation_logs]
            dataset_type_counts = pd.Series(dataset_types).value_counts()
            
            rl_col4.metric("🏷️ Dataset Types", len(dataset_type_counts))
            
            # Show dataset type breakdown
            if len(dataset_type_counts) > 0:
                st.write("**Dataset Type Distribution:**")
                dataset_chart_data = pd.DataFrame({
                    'Dataset Type': dataset_type_counts.index,
                    'Count': dataset_type_counts.values
                })
                st.bar_chart(dataset_chart_data.set_index('Dataset Type'))
            
            # Show feedback usage statistics
            if st.session_state.feedback_engine:
                st.write("**Available Feedback Contexts:**")
                context_stats = []
                for context_name, context_data in st.session_state.feedback_engine.dataset_contexts.items():
                    if context_name != 'default':
                        context_stats.append({
                            'Context': context_name,
                            'Feedback Entries': context_data.get('total_feedback_count', 0),
                            'Last Updated': context_data.get('last_updated', 'Unknown')
                        })
                
                if context_stats:
                    context_df = pd.DataFrame(context_stats)
                    st.dataframe(context_df, use_container_width=True)
                else:
                    st.info("No feedback contexts available yet. Use the Human Feedback tab to create feedback data.")
            
            if st.session_state.feedback_engine:
                total_rl_feedback = 0
                for dtype in st.session_state.feedback_engine.dataset_contexts.keys():
                    if dtype != 'default':
                        context_data = st.session_state.feedback_engine.dataset_contexts.get(dtype, {})
                        feedback_count = context_data.get('total_feedback_count', 0)
                        total_rl_feedback += feedback_count
                
                if total_rl_feedback > 0:
                    st.subheader("🧠 Reinforcement Learning Insights")
                    rl_col1, rl_col2 = st.columns(2)
                    
                    with rl_col1:
                        st.metric("🎓 Feedback Entries Used", total_rl_feedback)
                    
                    with rl_col2:
                        rl_applied = sum(1 for log in validation_logs if log.get('reinforcement_metadata', {}).get('reinforcement_applied', False))
                        st.metric("🤖 RL-Enhanced Validations", rl_applied)
        else:
            st.info("📊 No analytics data available. Complete validation to see insights.")
    else:
        st.info("📊 Analytics will appear here after validation is completed.")

with tab5:
    st.markdown('<h2 class="section-header">💾 Download Results</h2>', unsafe_allow_html=True)
    
    if st.session_state.get('validation_completed', False):
        validation_logs = st.session_state.get('validation_logs', [])
        corrected_mappings = st.session_state.get('corrected_mappings', [])
        
        if validation_logs and corrected_mappings:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            
            # Calculate statistics for reports
            total_mappings = len(validation_logs)
            valid_count = sum(1 for log in validation_logs if log.get('validation_status') == 'VALID')
            corrected_count = sum(1 for log in validation_logs if log.get('validation_status') == 'CORRECTED')
            invalid_count = sum(1 for log in validation_logs if log.get('validation_status') == 'INVALID')
            error_count = sum(1 for log in validation_logs if log.get('validation_status') == 'ERROR')
            
            scores = [log.get('validation_score', 0) for log in validation_logs if isinstance(log.get('validation_score'), (int, float))]
            avg_score = sum(scores) / len(scores) if scores else 0
            total_issues = sum(len(log.get('issues_found', [])) for log in validation_logs)
            total_changes = sum(len(log.get('changes_made', [])) for log in validation_logs)
            
            st.subheader("📁 Available Downloads")
            
            # Add preview functionality
            st.subheader("👁️ Preview Files Before Download")
            
            preview_col1, preview_col2 = st.columns(2)
            
            with preview_col1:
                # Check if any corrections were made
                human_corrected_count = sum(1 for mapping in corrected_mappings if mapping.get('Human_Corrected', False))
                
                if st.button("🔍 Preview Corrected Mappings", use_container_width=True):
                    st.subheader("📄 Corrected Mappings Preview")
                    
                    # Show update status
                    if human_corrected_count > 0:
                        st.success(f"✅ {human_corrected_count} mapping(s) have been manually corrected via Direct Field Editor")
                        st.info("💡 The preview below shows the updated mappings with your corrections applied")
                    else:
                        st.info("ℹ️ No manual corrections have been applied yet")
                    
                    with st.expander("View Full Corrected Mappings JSON", expanded=True):
                        # Get the latest corrected mappings from session state (force refresh)
                        latest_corrected_mappings = st.session_state.get('corrected_mappings', [])
                        
                        # Add a timestamp to show when last updated
                        if latest_corrected_mappings:
                            last_updated = max(
                                [mapping.get('Last_Updated', '') for mapping in latest_corrected_mappings if mapping.get('Last_Updated')],
                                default=None
                            )
                            if last_updated:
                                st.caption(f"🕒 Last updated: {last_updated}")
                        
                        st.json(latest_corrected_mappings)
                        
            with preview_col2:
                if st.button("🔍 Preview Validation Logs", use_container_width=True):
                    st.subheader("📋 Validation Logs Preview")
                    validation_preview = {
                        "summary": {
                            "total_mappings": total_mappings,
                            "valid_count": valid_count,
                            "corrected_count": corrected_count,
                            "avg_score": round(avg_score, 2),
                            "total_issues": total_issues,
                            "total_changes": total_changes
                        },
                        "sample_logs": validation_logs[:3] if len(validation_logs) > 3 else validation_logs
                    }
                    with st.expander("View Validation Logs Preview", expanded=True):
                        st.json(validation_preview)
            
            st.divider()
            
            col1, col2 = st.columns(2)
            
            with col1:
                # Download corrected mappings JSON
                corrected_json = json.dumps(corrected_mappings, indent=2)
                st.download_button(
                    label="📄 Download Corrected Mappings (JSON)",
                    data=corrected_json,
                    file_name=f"corrected_mappings_{timestamp}.json",
                    mime="application/json",
                    use_container_width=True
                )
                
                # Download validation logs JSON
                validation_log_data = {
                    "validation_summary": {
                        "timestamp": datetime.now().isoformat(),
                        "total_mappings": total_mappings,
                        "validation_engine": "streamlit-gemini-ai-llm-judge",
                        "llm_model": "gemini-2.0-flash",
                        "reinforcement_learning": bool(st.session_state.get('enable_reinforcement', False)),
                        "project_name": st.session_state.get('project_name', 'Unknown'),
                        "summary_stats": {
                            "valid_mappings": valid_count,
                            "corrected_mappings": corrected_count,
                            "invalid_mappings": invalid_count,
                            "error_mappings": error_count,
                            "average_validation_score": avg_score,
                            "total_changes_made": total_changes,
                            "total_issues_found": total_issues
                        }
                    },
                    "detailed_logs": validation_logs
                }
                
                validation_json = json.dumps(validation_log_data, indent=2)
                st.download_button(
                    label="📋 Download Validation Logs (JSON)",
                    data=validation_json,
                    file_name=f"validation_logs_{timestamp}.json",
                    mime="application/json",
                    use_container_width=True
                )
            
            with col2:
                # Download human-readable report
                report_content = f"""STREAMLIT LLM-AS-A-JUDGE VALIDATION REPORT
{"=" * 60}
Validation Date: {datetime.now().isoformat()}
Engine: Streamlit Gemini AI LLM Judge (gemini-2.0-flash)
Project: {st.session_state.get('project_name', 'Unknown')}
Method: Interactive LLM-as-a-Judge with Reinforcement Learning

SUMMARY:
  Total Mappings: {total_mappings}
  Valid: {valid_count}
  Corrected: {corrected_count}
  Invalid: {invalid_count}
  Errors: {error_count}
  Average Score: {avg_score:.1f}/10
  Total Issues Found: {total_issues}
  Total LLM Changes: {total_changes}

DETAILED VALIDATION RESULTS:
{"-" * 60}

"""
                
                for log in validation_logs:
                    report_content += f"""MAPPING #{log.get('mapping_id', 'Unknown')}: {log.get('target_field', 'Unknown')}
Status: {log.get('validation_status', 'Unknown')}
Score: {log.get('validation_score', 'N/A')}/10
Original Source: {format_field_for_display(log.get('original_source_field', 'Unknown'))}
Corrected Source: {format_field_for_display(log.get('corrected_source_field', 'Unknown'))}
LLM Analysis: {log.get('llm_reasoning', 'N/A')[:200]}...

Issues Found:
"""
                    for issue in log.get('issues_found', []):
                        report_content += f"  - {issue}\n"
                    
                    report_content += "Changes Made:\n"
                    for change in log.get('changes_made', []):
                        report_content += f"  - {change}\n"
                    
                    report_content += f"{'-' * 40}\n\n"
                
                st.download_button(
                    label="📃 Download Human-Readable Report (TXT)",
                    data=report_content,
                    file_name=f"validation_report_{timestamp}.txt",
                    mime="text/plain",
                    use_container_width=True
                )
                
                # Download Excel report
                try:
                    results_df = pd.DataFrame([
                        {
                            'Mapping_ID': log.get('mapping_id', ''),
                            'Target_Field': log.get('target_field', ''),
                            'Validation_Status': log.get('validation_status', ''),
                            'Validation_Score': log.get('validation_score', 0),
                            'Original_Source_Field': format_field_for_display(log.get('original_source_field', '')),
                            'Corrected_Source_Field': format_field_for_display(log.get('corrected_source_field', '')),
                            'Issues_Count': len(log.get('issues_found', [])),
                            'Changes_Count': len(log.get('changes_made', [])),
                            'LLM_Reasoning': log.get('llm_reasoning', '')[:500]  # Truncate for Excel
                        }
                        for log in validation_logs
                    ])
                    
                    # Convert to Excel bytes
                    excel_buffer = io.BytesIO()
                    with pd.ExcelWriter(excel_buffer, engine='openpyxl') as writer:
                        results_df.to_excel(writer, index=False, sheet_name='Validation Results')
                    
                    st.download_button(
                        label="📊 Download Excel Report (XLSX)",
                        data=excel_buffer.getvalue(),
                        file_name=f"validation_results_{timestamp}.xlsx",
                        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                        use_container_width=True
                    )
                except Exception as e:
                    st.warning(f"⚠️ Excel export not available: {str(e)}")
            
            # Download all files as ZIP
            st.subheader("📦 Download All Files")
            
            if st.button("� Create ZIP Package", type="primary", use_container_width=True):
                zip_buffer = io.BytesIO()
                
                with zipfile.ZipFile(zip_buffer, 'w', zipfile.ZIP_DEFLATED) as zip_file:
                    # Add JSON files
                    zip_file.writestr(f"corrected_mappings_{timestamp}.json", corrected_json)
                    zip_file.writestr(f"validation_logs_{timestamp}.json", validation_json)
                    zip_file.writestr(f"validation_report_{timestamp}.txt", report_content)
                    
                    # Add Excel if available
                    try:
                        zip_file.writestr(f"validation_results_{timestamp}.xlsx", excel_buffer.getvalue())
                    except:
                        pass
                
                st.download_button(
                    label="📦 Download ZIP Package",
                    data=zip_buffer.getvalue(),
                    file_name=f"llm_validation_results_{timestamp}.zip",
                    mime="application/zip",
                    use_container_width=True
                )
        else:
            st.info("💾 No results available for download. Complete validation first.")
    else:
        st.info("💾 Download options will appear here after validation is completed.")



# ============================================================================
# STREAMLIT: App Footer and Instructions
# ============================================================================

# Add some spacing
st.markdown("<br><br>", unsafe_allow_html=True)

# Footer with instructions
st.markdown("---")
st.markdown("### � How to Run This App")

instructions_col1, instructions_col2 = st.columns(2)

with instructions_col1:
    st.markdown("""
    **� To run this Streamlit app:**
    
    1. Save this notebook as a Python file (.py)
    2. Install required packages:
       ```bash
       pip install streamlit pandas google-generativeai openpyxl
       ```
    3. Run the app:
       ```bash
       streamlit run streamlit_llm_as_a_judge.py
       ```
    """)

with instructions_col2:
    st.markdown("""
    **📋 App Features:**
    
    ✅ Interactive file upload (JSON)  
    ✅ Real-time LLM validation progress  
    ✅ Editable validation results  
    ✅ Analytics dashboard  
    ✅ Multiple download formats  
    ✅ Reinforcement learning integration  
    ✅ Error handling and debugging  
    """)

# App information
st.markdown("---")
info_col1, info_col2, info_col3 = st.columns(3)

with info_col1:
    st.info("""
    **🤖 Powered By:**
    - Google Gemini AI
    - Streamlit Framework
    - Reinforcement Learning
    """)

with info_col2:
    st.success("""
    **✨ Key Benefits:**
    - No hardcoded file paths
    - Interactive validation
    - Real-time progress tracking
    """)

with info_col3:
    st.warning("""
    **⚠️ Requirements:**
    - Valid Gemini API key
    - JSON format files
    - Stable internet connection
    """)

# Final status
if st.session_state.get('validation_completed', False):
    st.success("🎉 **Streamlit LLM-as-a-Judge App Ready!** All features are functional and ready for production use.")
else:
    st.info("📋 **Streamlit LLM-as-a-Judge App Loaded!** Upload your files and start validation to see the magic happen.")



