IMAGE_PROMPT = (
    "You are looking at a photo of a cash envelope or cash from a gift "
    "ledger. Extract the handwritten guest name on the envelope. "
    "If no name is visible or legible, return an empty string for name. "
    'Respond ONLY with valid JSON in this exact shape: '
    '{"name": "<guest name or empty string>"}'
)
