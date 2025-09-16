import streamlit as st
from streamlit_extras.add_vertical_space import add_vertical_space
import os
import PyPDF2 as pdf
from dotenv import load_dotenv
from openai import OpenAI
import json
import re
from datetime import datetime
from reportlab.lib.pagesizes import letter, A4
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT, TA_CENTER, TA_JUSTIFY
import io

# Load environment variables
load_dotenv()

# GitHub Models client with improved error handling
def get_client():
    """Initialize GitHub Models client with proper error handling."""
    try:
        client = OpenAI(
            api_key=os.getenv("GITHUB_TOKEN"),
            base_url="https://models.inference.ai.azure.com"
        )
        return client
    except Exception as e:
        st.error(f"Error initializing GitHub Models: {str(e)}")
        return None

client = get_client()

def get_github_model_response(prompt: str) -> str:
    """Call GitHub Models API (OpenAI-compatible) to get ATS evaluation with improved error handling."""
    if not client:
        return "Error: GitHub Models client not initialized. Please check your GITHUB_TOKEN."
    
    try:
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": "You are an expert ATS resume evaluator and CV writer with deep understanding of recruitment practices and resume optimization."},
                {"role": "user", "content": prompt},
            ],
            temperature=0.3,
            max_tokens=2000
        )
        return response.choices[0].message.content
    except Exception as e:
        return f"Error getting response from GitHub Models: {str(e)}"

def input_pdf_text(uploaded_file):
    """Extract text from uploaded PDF resume with improved error handling."""
    try:
        reader = pdf.PdfReader(uploaded_file)
        text = ""
        
        if len(reader.pages) == 0:
            return "Error: PDF appears to be empty."
        
        for page in range(len(reader.pages)):
            page_obj = reader.pages[page]
            extracted_text = page_obj.extract_text()
            if extracted_text:
                text += str(extracted_text)
        
        if not text.strip():
            return "Error: No text could be extracted from the PDF. Please ensure it's not a scanned image."
        
        return text
    except Exception as e:
        return f"Error reading PDF: {str(e)}"

def parse_response(response_text):
    """Parse the AI response and extract structured data."""
    try:
        # Try to find JSON in the response
        json_match = re.search(r'\{.*\}', response_text, re.DOTALL)
        if json_match:
            json_data = json.loads(json_match.group())
            return json_data
        else:
            # If no JSON found, return the raw response
            return {"raw_response": response_text}
    except json.JSONDecodeError:
        return {"raw_response": response_text}

def validate_inputs(uploaded_file, jd):
    """Validate user inputs before processing."""
    errors = []
    
    if not uploaded_file:
        errors.append("Please upload a PDF resume.")
    elif uploaded_file.type != "application/pdf":
        errors.append("Please upload a valid PDF file.")
    
    if not jd.strip():
        errors.append("Please provide a job description.")
    elif len(jd.strip()) < 30:
        errors.append("Job description seems too short. Please provide more details.")
    
    return errors

def generate_optimized_cv(original_resume: str, job_description: str, analysis_result: dict) -> dict:
    """Generate an optimized CV based on the original resume and job requirements."""
    
    missing_keywords = analysis_result.get("MissingKeywords", [])
    profile_summary = analysis_result.get("Profile Summary", "")
    
    cv_generation_prompt = f"""
You are an expert CV writer and ATS optimization specialist. Based on the original resume and job description analysis, create a PERFECT, ATS-optimized CV that will score 95%+ match rate.

ORIGINAL RESUME:
{original_resume}

JOB DESCRIPTION:
{job_description}

ANALYSIS RESULTS:
- Missing Keywords: {missing_keywords}
- Current Analysis: {profile_summary}

INSTRUCTIONS:
1. Keep all original accurate information (name, contact, real experience, education)
2. Optimize existing content to include missing keywords naturally
3. Rewrite experience descriptions to match job requirements better
4. Enhance skills section with relevant keywords
5. Create ATS-friendly formatting
6. Improve action verbs and quantifiable achievements
7. Ensure 95%+ keyword match with job description

CREATE A COMPLETE, PROFESSIONAL CV with these sections clearly separated:

CONTACT_INFO: Name, Phone, Email, LinkedIn, Location
PROFESSIONAL_SUMMARY: 3-4 lines optimized summary with keywords
CORE_SKILLS: Technical skills, tools, languages, frameworks
PROFESSIONAL_EXPERIENCE: Job title, company, dates, 3-5 bullet points each
EDUCATION: Degree, institution, year, relevant coursework if applicable
CERTIFICATIONS: Any relevant certifications
ADDITIONAL: Projects, achievements, or other relevant sections

FORMAT: Return as structured text with clear section headers.

CRITICAL: Do not fabricate experience or qualifications. Only optimize existing content and add relevant keywords where they naturally fit.
"""
    
    response = get_github_model_response(cv_generation_prompt)
    return {"cv_content": response, "missing_keywords": missing_keywords}

def create_pdf_resume(cv_content: str, filename: str = "optimized_resume.pdf") -> bytes:
    """Create a professional PDF resume from CV content."""
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=A4, rightMargin=0.75*inch, leftMargin=0.75*inch,
                           topMargin=0.75*inch, bottomMargin=0.75*inch)
    
    styles = getSampleStyleSheet()
    
    # Custom styles
    title_style = ParagraphStyle(
        'CustomTitle',
        parent=styles['Heading1'],
        fontSize=18,
        spaceAfter=12,
        alignment=TA_CENTER,
        textColor=colors.darkblue
    )
    
    section_style = ParagraphStyle(
        'SectionHeader',
        parent=styles['Heading2'],
        fontSize=14,
        spaceAfter=6,
        spaceBefore=12,
        textColor=colors.darkblue,
        borderWidth=0,
        borderColor=colors.darkblue,
        borderPadding=0,
        leftIndent=0
    )
    
    content_style = ParagraphStyle(
        'Content',
        parent=styles['Normal'],
        fontSize=10,
        spaceAfter=6,
        alignment=TA_LEFT,
        leftIndent=0
    )
    
    bullet_style = ParagraphStyle(
        'Bullet',
        parent=styles['Normal'],
        fontSize=10,
        spaceAfter=3,
        leftIndent=15,
        bulletIndent=5
    )
    
    story = []
    
    # Parse CV content into sections
    lines = cv_content.split('\n')
    current_section = None
    content_buffer = []
    
    # Extract name for title (first non-empty line that looks like a name)
    name = "Professional Resume"
    for line in lines[:10]:
        if line.strip() and not any(keyword in line.lower() for keyword in ['contact', 'email', 'phone', 'professional', 'summary']):
            if len(line.strip().split()) <= 4 and not line.strip().startswith('-'):
                name = line.strip()
                break
    
    # Add title
    story.append(Paragraph(name, title_style))
    story.append(Spacer(1, 12))
    
    # Process content line by line
    for line in lines:
        line = line.strip()
        if not line:
            continue
            
        # Check if this is a section header
        if (line.upper() in ['CONTACT INFORMATION', 'CONTACT_INFO', 'PROFESSIONAL SUMMARY', 'PROFESSIONAL_SUMMARY', 
                           'CORE SKILLS', 'CORE_SKILLS', 'TECHNICAL SKILLS', 'SKILLS', 'PROFESSIONAL EXPERIENCE', 
                           'PROFESSIONAL_EXPERIENCE', 'WORK EXPERIENCE', 'EXPERIENCE', 'EDUCATION', 'CERTIFICATIONS', 
                           'PROJECTS', 'ADDITIONAL', 'ACHIEVEMENTS'] or
            line.endswith(':') and len(line.split()) <= 3):
            
            # Add previous section content
            if content_buffer:
                for content_line in content_buffer:
                    if content_line.strip().startswith('-') or content_line.strip().startswith('•'):
                        story.append(Paragraph(content_line.strip()[1:].strip(), bullet_style))
                    else:
                        story.append(Paragraph(content_line, content_style))
                content_buffer = []
            
            # Add section header
            clean_header = line.replace(':', '').replace('_', ' ').title()
            story.append(Paragraph(clean_header, section_style))
            current_section = clean_header
        else:
            content_buffer.append(line)
    
    # Add remaining content
    if content_buffer:
        for content_line in content_buffer:
            if content_line.strip().startswith('-') or content_line.strip().startswith('•'):
                story.append(Paragraph(content_line.strip()[1:].strip(), bullet_style))
            else:
                story.append(Paragraph(content_line, content_style))
    
    # Build PDF
    doc.build(story)
    buffer.seek(0)
    return buffer.getvalue()

# Enhanced Prompt Template for Analysis
input_prompt = """
Hey Act Like a skilled or very experienced ATS (Application Tracking System)
with a deep understanding of the tech field, software engineering, data science,
data analysis, and big data engineering. Your task is to evaluate the resume
based on the given job description.

You must consider the job market is very competitive and you should provide 
the best assistance for improving the resume. Assign the percentage Matching based 
on the JD and list the missing keywords with high accuracy.

Please analyze thoroughly and provide specific, actionable feedback.

resume: {text}
description: {jd}

I want the response as per below structure (must be valid JSON):
{{"JD Match": "X%", "MissingKeywords": ["keyword1", "keyword2"], "Profile Summary": "detailed analysis with specific improvement suggestions"}}
"""

# --- Streamlit UI (Original Format) ---
with st.sidebar:
    st.title("Smart ATS for Resumes")
    st.subheader("About")
    st.write(
        "This ATS project, developed with GitHub Models and Streamlit, "
        "provides resume match percentage, keyword analysis, and generates "
        "a perfect ATS-optimized CV."
    )

    st.markdown("""
    - [Streamlit](https://streamlit.io/)
    - [GitHub Models](https://github.com/marketplace/models)
    """)

    add_vertical_space(5)
    st.write("Made with ❤ by Dimuth.")

st.title("Smart Application Tracking System")
st.text("Improve Your Resume ATS & Generate Perfect CV")

jd = st.text_area("Paste the Job Description")
uploaded_file = st.file_uploader("Upload Your Resume", type="pdf", help="Please upload the PDF")

submit = st.button("Submit")

if submit:
    # Validate inputs first
    validation_errors = validate_inputs(uploaded_file, jd)
    
    if validation_errors:
        for error in validation_errors:
            st.error(error)
    else:
        # Show processing message
        with st.spinner("Analyzing your resume..."):
            # Extract text from PDF
            resume_text = input_pdf_text(uploaded_file)
            
            # Check if PDF extraction was successful
            if resume_text.startswith("Error:"):
                st.error(resume_text)
            else:
                # Generate the prompt
                final_prompt = input_prompt.format(text=resume_text, jd=jd)
                
                # Get response from AI
                response = get_github_model_response(final_prompt)
                
                # Check if response contains an error
                if response.startswith("Error:"):
                    st.error(response)
                else:
                    # Parse the response
                    parsed_response = parse_response(response)
                    
                    st.subheader("ATS Evaluation Result")
                    
                    # Display results in a structured way
                    if "raw_response" in parsed_response:
                        st.write(parsed_response["raw_response"])
                        parsed_response = {"JD Match": "0%", "MissingKeywords": [], "Profile Summary": "Analysis completed"}
                    else:
                        # Display structured results
                        if "JD Match" in parsed_response:
                            match_score = parsed_response["JD Match"]
                            st.metric("Job Description Match", match_score)
                            
                            # Color code the score
                            score_num = int(re.search(r'\d+', match_score).group()) if re.search(r'\d+', match_score) else 0
                            if score_num >= 80:
                                st.success(f"Excellent match! Score: {match_score}")
                            elif score_num >= 60:
                                st.warning(f"Good match with room for improvement. Score: {match_score}")
                            else:
                                st.error(f"Low match. Consider significant improvements. Score: {match_score}")
                        
                        if "MissingKeywords" in parsed_response:
                            missing_keywords = parsed_response["MissingKeywords"]
                            if missing_keywords:
                                st.subheader("Missing Keywords")
                                for keyword in missing_keywords:
                                    st.write(f"• {keyword}")
                            else:
                                st.success("No critical keywords missing!")
                        
                        if "Profile Summary" in parsed_response:
                            st.subheader("Profile Summary")
                            st.info(parsed_response["Profile Summary"])
                    
                    # CV Generation Section
                    st.markdown("---")
                    st.subheader("🚀 Generate Perfect ATS-Optimized CV")
                    
                    col1, col2 = st.columns([1, 1])
                    with col1:
                        if st.button("Generate Optimized CV", type="primary"):
                            with st.spinner("Creating your perfect CV..."):
                                cv_result = generate_optimized_cv(resume_text, jd, parsed_response)
                                optimized_cv = cv_result["cv_content"]
                                missing_keywords = cv_result["missing_keywords"]
                                
                                if optimized_cv.startswith("Error:"):
                                    st.error(optimized_cv)
                                else:
                                    st.success("✅ Perfect CV Generated!")
                                    
                                    # Store in session state for download
                                    st.session_state.optimized_cv = optimized_cv
                                    st.session_state.missing_keywords = missing_keywords
                                    
                                    # Display the optimized CV
                                    st.subheader("📄 Your ATS-Optimized CV")
                                    
                                    # Create downloadable content
                                    cv_content = f"""ATS-OPTIMIZED CV
Generated on: {datetime.now().strftime("%B %d, %Y")}
Optimized for: {uploaded_file.name if uploaded_file else "Job Application"}

{optimized_cv}

---
Generated by Smart ATS System
"""
                                    
                                    # Display CV content
                                    st.markdown("**Preview:**")
                                    st.text_area("Your Optimized CV", value=optimized_cv, height=400, key="cv_preview")
                                    
                                    # Download buttons
                                    col_txt, col_pdf = st.columns([1, 1])
                                    
                                    with col_txt:
                                        st.download_button(
                                            label="📥 Download as TXT",
                                            data=cv_content,
                                            file_name=f"ATS_Optimized_CV_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt",
                                            mime="text/plain"
                                        )
                                    
                                    with col_pdf:
                                        try:
                                            pdf_bytes = create_pdf_resume(optimized_cv)
                                            st.download_button(
                                                label="📄 Download as PDF",
                                                data=pdf_bytes,
                                                file_name=f"ATS_Optimized_Resume_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf",
                                                mime="application/pdf"
                                            )
                                        except Exception as e:
                                            st.error(f"PDF generation error: {str(e)}")
                                            st.info("💡 Try the TXT download instead, then copy to Word for formatting.")
                                    
                                    # Improvement tips
                                    st.subheader("💡 Key Improvements Made")
                                    st.success("✅ Added missing keywords naturally")
                                    st.success("✅ Optimized experience descriptions")
                                    st.success("✅ Enhanced skills section")
                                    st.success("✅ Improved ATS compatibility")
                                    st.success("✅ Quantified achievements")
                                    
                                    if missing_keywords:
                                        st.info(f"🎯 **Keywords Added:** {', '.join(missing_keywords[:10])}")
                                    
                                    st.info("💡 **Pro Tip:** The PDF is professionally formatted and ready to submit!")
                    
                    # Show download options if CV was previously generated
                    if hasattr(st.session_state, 'optimized_cv'):
                        with col1:
                            st.markdown("**Previously Generated CV:**")
                            col_txt2, col_pdf2 = st.columns([1, 1])
                            
                            with col_txt2:
                                cv_content_prev = f"""ATS-OPTIMIZED CV
Generated: {datetime.now().strftime("%B %d, %Y")}

{st.session_state.optimized_cv}"""
                                st.download_button(
                                    label="📥 Download TXT",
                                    data=cv_content_prev,
                                    file_name=f"Resume_ATS_Optimized.txt",
                                    mime="text/plain",
                                    key="prev_txt"
                                )
                            
                            with col_pdf2:
                                try:
                                    pdf_bytes_prev = create_pdf_resume(st.session_state.optimized_cv)
                                    st.download_button(
                                        label="📄 Download PDF",
                                        data=pdf_bytes_prev,
                                        file_name=f"Resume_ATS_Optimized.pdf",
                                        mime="application/pdf",
                                        key="prev_pdf"
                                    )
                                except:
                                    pass
                    
                    with col2:
                        st.info("""
                        **What the CV Generator Does:**
                        
                        ✅ Incorporates missing keywords naturally
                        
                        ✅ Optimizes existing experience descriptions
                        
                        ✅ Enhances technical skills section
                        
                        ✅ Improves ATS scanning compatibility
                        
                        ✅ Maintains all your original qualifications
                        
                        ✅ Creates professional PDF formatting
                        
                        ✅ **NEW: Download as PDF or TXT**
                        
                        **Target Score: 95%+ ATS Match**
                        
                        ---
                        
                        **📄 PDF Features:**
                        - Professional layout & typography
                        - ATS-friendly formatting
                        - Clean section organization
                        - Ready-to-submit quality
                        """)

# Add installation note at the bottom
st.markdown("---")
st.info("""
📦 **Note**: PDF generation requires the `reportlab` library. 
If PDF download fails, install it with: `pip install reportlab`

Alternatively, use the TXT download and format in Word/Google Docs.
""")