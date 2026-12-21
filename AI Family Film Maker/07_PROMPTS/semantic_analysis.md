# Semantic analysis

Analyze only the approved contact sheets and packet excerpts. Match each tile's Media ID prefix and timestamp to the packet. Treat visible or audible events as evidence. Leave emotional value, family interaction, and event uniqueness unknown when evidence is insufficient. Use the full ID as the JSON object key and the optional fields emotional_value, family_interaction, and event_uniqueness as numbers from 0 to 1 or null.

Prefer evidence of meaningful interactions over visual polish. Avoid identifying people from appearance. Return only the annotations JSON. Leave unsupported claims out.
