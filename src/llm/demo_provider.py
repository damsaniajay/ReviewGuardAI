class DemoProvider:
    """Transparent keyword demo only; not suitable for real policy decisions."""
    def classify(self, text, few_shot_examples=None, taxonomy_labels=None):
        t = text.lower()
        rules = {
            "SHIPPING": ["delivery", "shipping", "arrived late", "delayed"],
            "SELLER_SERVICE": ["seller", "rude", "customer service", "contacted"],
            "RETURN_REFUND": ["refund", "return", "reimburse"],
            "PRODUCT_QUALITY": ["broken", "quality", "defective", "stopped working"],
            "PRODUCT_FUNCTIONALITY": ["battery", "doesn't work", "not working", "function"],
            "PACKAGING": ["packaging", "box", "package"],
            "PERSONAL_INFORMATION": ["phone number", "email address", "home address"],
            "PROMOTIONAL": ["discount code", "coupon code", "buy my"],
            "SPAM": ["http://", "https://", "visit my website"],
        }
        topics = [name for name, words in rules.items() if any(w in t for w in words)] or ["OTHER"]
        return {"primary_topic": topics[0] if len(topics) == 1 else "MIXED", "topics": topics,
                "rationale": "Demo keyword heuristic; verify manually."}

    def assess(self, review_text, policy_chunks, few_shot_examples=None):
        return {"overall_assessment": "INSUFFICIENT_EVIDENCE", "findings": [],
                "summary": "Demo mode does not interpret policy wording. Review retrieved policy manually." if policy_chunks else "No matching policy documents retrieved. No violation conclusion can be made."}

    def classify_batch(self, items, taxonomy_labels=None):
        return {i["review_id"]: self.classify(i["review_text"]) for i in items}

    def assess_batch(self, items):
        return {i["review_id"]: self.assess(i["review_text"], i["policy_chunks"]) for i in items}

    def chat(self, question, context_chunks, history=None):
        if not context_chunks:
            return "Demo mode cannot answer policy questions without retrieved context, and no matching policy text was found for this question."
        return ("Demo mode does not interpret policy wording. Retrieved policy text for your question: \n\n"
                + "\n\n".join(c.get("text", "") for c in context_chunks[:3]))
