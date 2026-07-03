# AWS Setup Guide 

You only need 3 things from AWS. No Knowledge Base, no OpenSearch.

---

## 1. AWS Account
- https://aws.amazon.com → Create free account
- Recommended region: **us-east-1**

---

## 2. Enable Titan Embeddings in Bedrock
1. AWS Console → search "Bedrock" → open it
2. Left sidebar → **Model access** → Manage model access
3. Check: **Amazon Titan Embeddings V2** 
4. Save changes — approved instantly

That's the only model you need.

---

## 3. Create IAM User
1. AWS Console → IAM → Users → Create user
2. Username: `rag-app-user`
3. Attach policy: `AmazonBedrockFullAccess`
4. Create user → Security credentials → Create access key
5. Choose: **Application running outside AWS**
6. **Save the Access Key ID and Secret — you only see secret once**

---

## What goes in .env

```
AWS_ACCESS_KEY_ID=AKIA...
AWS_SECRET_ACCESS_KEY=...
AWS_REGION=us-east-1
```

That's it. No KB_ID needed.

---

## OpenAI
1. https://platform.openai.com → API Keys → Create new secret key
2. Add $5 minimum credit under Billing

```
OPENAI_API_KEY=sk-...
OPENAI_MODEL=gpt-4o-mini
```