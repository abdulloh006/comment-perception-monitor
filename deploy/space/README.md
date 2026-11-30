---
title: Comment Perception Monitor
emoji: 💬
colorFrom: blue
colorTo: red
sdk: docker
app_port: 7860
pinned: false
license: mit
short_description: Paste a YouTube link to see the toxicity, tone and questions in its comments
---

# Comment Perception Monitor

Paste a YouTube link and see how its comment section feels: toxicity (scored by our fast and fair **DistilBERT v2**), sentiment, the questions viewers ask, and word-level explanations of why a comment was flagged.

Kholdorov Abdulloh and Vasilev Ivan · Deep Learning, Kyungdong University, 2026 · Code: https://github.com/abdulloh006/comment-perception-monitor

**Space settings needed:**
- Secret `YOUTUBE_API_KEY`: a YouTube Data API v3 key
- Variable `TOXICITY_EN_MODEL`: the Hugging Face ID of DistilBERT v2, e.g. `<user>/distilbert-v2-fair-toxicity`
