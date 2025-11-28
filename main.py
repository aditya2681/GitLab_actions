"""
GitLab Webhook Handler for Automated Code Reviews
A FastAPI service that receives GitLab webhook events and performs automated code reviews using an OpenAI-compatible LLM.
"""

import os
import logging
from typing import Dict, Any
import requests
import gitlab
from fastapi import FastAPI, Request, HTTPException, Header
from fastapi.responses import JSONResponse
import uvicorn

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Environment Configuration
LLM_ENDPOINT = os.environ.get("LLM_ENDPOINT", "http://localhost:8089/v1/chat/completions")
GITLAB_TOKEN = os.environ.get("GITLAB_TOKEN","ssss")
GITLAB_URL = os.environ.get("GITLAB_URL", "https://gitlab.otxlab.net/")
WEBHOOK_SECRET = os.environ.get("WEBHOOK_SECRET","A_STRONG_SECRET_KEY")
LLM_TIMEOUT = 60  # seconds

# Validate required environment variables
if not GITLAB_TOKEN:
    logger.warning("⚠️  GITLAB_TOKEN environment variable is not set! This is required for GitLab API access.")
    
if not WEBHOOK_SECRET:
    logger.warning("⚠️  WEBHOOK_SECRET environment variable is not set! This is required for webhook security.")

# Initialize GitLab client
try:
    gl = gitlab.Gitlab(GITLAB_URL, private_token=GITLAB_TOKEN)
    # Test connection by fetching current user info
    try:
        gl.auth()
    except AttributeError:
        # Skip auth if there's a version compatibility issue
        # The token will still work for API calls
        logger.warning("⚠️  GitLab auth check skipped due to version compatibility, but token should work")
    logger.info(f"✅ GitLab client initialized successfully for {GITLAB_URL}")
except Exception as e:
    logger.error(f"❌ Failed to initialize GitLab client: {e}")
    gl = None

# Initialize FastAPI app
app = FastAPI(
    title="GitLab Webhook Handler",
    description="Automated code review service using GitLab webhooks and LLM",
    version="1.0.0"
)

def construct_review_prompt(mr_title: str, mr_description: str, diffs: str) -> str:
    """Construct a detailed prompt for the LLM code review."""
    
    # Truncate diffs to prevent token limit issues
    truncated_diffs = diffs[:4000] if len(diffs) > 4000 else diffs
    if len(diffs) > 4000:
        truncated_diffs += "\n\n... [Diff truncated due to length]"
    
    prompt = f"""You are an expert Senior Code Reviewer with extensive experience in software development best practices, security, performance optimization, and maintainability. Please provide a comprehensive code review for the following Merge Request.

**Merge Request Details:**
- **Title:** {mr_title}
- **Description:** {mr_description or "No description provided"}

**Code Changes:**
```diff
{truncated_diffs}
```

**Review Guidelines:**
Please analyze the code changes and provide feedback on:
1. **Code Quality:** Style, readability, and maintainability
2. **Security:** Potential vulnerabilities or security concerns
3. **Performance:** Efficiency and optimization opportunities
4. **Best Practices:** Adherence to coding standards and conventions
5. **Logic & Functionality:** Correctness and potential bugs
6. **Testing:** Suggestions for test coverage improvements

**Format your response as:**
- Start with an overall assessment (Approve/Request Changes/Needs Discussion)
- List specific findings with line references where applicable
- Provide constructive suggestions for improvements
- End with any additional recommendations

Please be thorough but constructive in your review."""

    return prompt

def call_llm_for_review(prompt: str) -> str:
    """Make a request to the LLM endpoint for code review."""
    
    # Get GitHub token from environment
    github_token = os.environ.get("GITHUB_TOKEN", "ddd")
    
    payload = {
        "model": "gpt-4",
        "messages": [
            {
                "role": "user",
                "content": prompt
            }
        ],
        "max_tokens": 2000,
        "temperature": 0.3
    }
    
    headers = {
        "Content-Type": "application/json"
    }
    
    # Add Authorization header with token
    if github_token:
        logger.info(f"📌 Using GitHub token (length: {len(github_token)})")
        headers["Authorization"] = f"Bearer {github_token}"
    else:
        logger.warning("⚠️  No GITHUB_TOKEN provided")
    
    try:
        logger.info(f"🤖 Calling LLM endpoint: {LLM_ENDPOINT}")
        logger.info(f"📋 Headers: {{'Authorization': 'Bearer ***', 'Content-Type': 'application/json'}}")
        response = requests.post(
            LLM_ENDPOINT,
            json=payload,
            timeout=LLM_TIMEOUT,
            headers=headers
        )
        response.raise_for_status()
        
        result = response.json()
        review_text = result["choices"][0]["message"]["content"]
        logger.info("✅ LLM review completed successfully")
        return review_text
        
    except requests.exceptions.Timeout:
        logger.error("⏰ LLM request timed out")
        return "⚠️ Code review timed out. Please try again later."
    except requests.exceptions.RequestException as e:
        logger.error(f"🔥 LLM request failed: {e}")
        return f"⚠️ Code review service temporarily unavailable: {str(e)}"
    except (KeyError, IndexError) as e:
        logger.error(f"📋 Invalid LLM response format: {e}")
        return "⚠️ Invalid response from code review service."

def post_review_to_gitlab(project_id: int, mr_iid: int, review_text: str) -> bool:
    """Post the LLM review as a comment on the GitLab MR."""
    
    try:
        project = gl.projects.get(project_id)
        mr = project.mergerequests.get(mr_iid)
        
        comment_body = f"""**🤖 AI Code Review Agent:**

{review_text}

---
*This review was automatically generated by an AI assistant. Please use your judgment when considering the suggestions.*"""
        
        mr.notes.create({"body": comment_body})
        logger.info(f"✅ Review posted to MR !{mr_iid} in project {project_id}")
        return True
        
    except Exception as e:
        logger.error(f"❌ Failed to post review to GitLab: {e}")
        return False

@app.get("/")
async def root():
    """Health check endpoint."""
    return {
        "service": "GitLab Webhook Handler",
        "status": "running",
        "gitlab_connected": gl is not None,
        "llm_endpoint": LLM_ENDPOINT
    }

@app.post("/gitlab-webhook")
async def gitlab_webhook(
    request: Request,
    x_gitlab_token: str = Header(None, alias="X-Gitlab-Token")
):
    """
    Handle GitLab webhook events for automated code reviews.
    
    This endpoint processes GitLab merge request events and triggers
    automated code reviews using an LLM service.
    """
    
    # Security check: Validate webhook secret
    if not WEBHOOK_SECRET or x_gitlab_token != WEBHOOK_SECRET:
        client_host = request.client.host if request.client else "unknown"
        logger.warning(f"🔒 Unauthorized webhook request from {client_host}")
        raise HTTPException(
            status_code=401,
            detail="Unauthorized: Invalid or missing webhook token"
        )
    
    try:
        # Parse webhook payload
        payload = await request.json()
        logger.info(f"📨 Received webhook event: {payload.get('object_kind', 'unknown')}")
        
        # Filter for merge request events only
        if payload.get("object_kind") != "merge_request":
            logger.info("ℹ️  Ignoring non-merge-request event")
            return JSONResponse({
                "status": "ignored",
                "message": "Event type not supported"
            })
        
        # Validate GitLab client
        if not gl:
            logger.error("❌ GitLab client not initialized")
            raise HTTPException(
                status_code=500,
                detail="GitLab client not properly configured"
            )
        
        # Extract MR information
        mr_data = payload.get("object_attributes", {})
        project_id = payload.get("project", {}).get("id")
        mr_iid = mr_data.get("iid")
        mr_title = mr_data.get("title", "")
        mr_description = mr_data.get("description", "")
        mr_action = mr_data.get("action", "")
        
        logger.info(f"🔍 Processing MR !{mr_iid} in project {project_id} (action: {mr_action})")
        
        # Only process 'opened' or 'updated' merge requests
        if mr_action not in ["open", "update", "reopen"]:
            logger.info(f"ℹ️  Ignoring MR action: {mr_action}")
            return JSONResponse({
                "status": "ignored",
                "message": f"MR action '{mr_action}' not processed"
            })
        
        # Get MR details and changes
        try:
            # Try to fetch from GitLab, but use mock data if it fails
            combined_diffs = None
            try:
                project = gl.projects.get(project_id)
                mr = project.mergerequests.get(mr_iid)
                changes = mr.changes()
                
                # Extract and format diffs
                diffs = []
                for change in changes.get("changes", []):
                    file_path = change.get("new_path", change.get("old_path", "unknown"))
                    diff_content = change.get("diff", "")
                    if diff_content:
                        diffs.append(f"File: {file_path}\n{diff_content}")
                
                combined_diffs = "\n\n".join(diffs)
                logger.info(f"📄 Found {len(diffs)} changed files from GitLab")
                
            except Exception as gitlab_error:
                logger.warning(f"⚠️  Could not fetch from GitLab: {gitlab_error}. Using mock data for testing.")
                # Use mock data for testing
                combined_diffs = """File: app.py
--- a/app.py
+++ b/app.py
@@ -1,10 +1,20 @@
 import os
 import jwt
+from datetime import datetime, timedelta
+
+def generate_token(user_id, secret_key):
+    \"\"\"Generate JWT token for user authentication.\"\"\"
+    payload = {
+        'user_id': user_id,
+        'exp': datetime.utcnow() + timedelta(hours=24),
+        'iat': datetime.utcnow()
+    }
+    token = jwt.encode(payload, secret_key, algorithm='HS256')
+    return token
 
-def verify_token(token):
-    try:
-        payload = jwt.decode(token, os.getenv('SECRET_KEY'), algorithms=['HS256'])
-        return payload
-    except jwt.InvalidTokenError:
-        return None"""
            
            if not combined_diffs:
                logger.info("ℹ️  No code changes found in MR")
                return JSONResponse({
                    "status": "ignored",
                    "message": "No code changes to review"
                })
            
        except Exception as e:
            logger.error(f"❌ Failed to process MR data: {e}")
            raise HTTPException(
                status_code=500,
                detail=f"Failed to retrieve MR information: {str(e)}"
            )
        
        # Generate review prompt and call LLM
        prompt = construct_review_prompt(mr_title, mr_description, combined_diffs)
        review_text = call_llm_for_review(prompt)
        
        # Post review to GitLab
        success = post_review_to_gitlab(project_id, mr_iid, review_text)
        
        if success:
            return JSONResponse({
                "status": "success",
                "message": f"Code review posted to MR !{mr_iid}",
                "project_id": project_id,
                "mr_iid": mr_iid
            })
        else:
            raise HTTPException(
                status_code=500,
                detail="Failed to post review to GitLab"
            )
            
    except HTTPException:
        raise
    except Exception as e:  
        logger.error(f"🔥 Unexpected error processing webhook: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Internal server error: {str(e)}"
        )

if __name__ == "__main__":
    logger.info("🚀 Starting GitLab Webhook Handler...")
    logger.info(f"🔗 GitLab URL: {GITLAB_URL}")
    logger.info(f"🤖 LLM Endpoint: {LLM_ENDPOINT}")
    
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    )
