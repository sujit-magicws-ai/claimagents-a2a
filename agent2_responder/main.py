"""Entry point for the Email Responder agent."""

from dotenv import load_dotenv

from .graph import build_graph


def main():
    """Run the email responder with sample input from Agent 1."""
    # Load environment variables
    load_dotenv()

    # Build the graph
    graph = build_graph()

    # Test with sample input (simulating output from Agent 1 Classifier)
    # This represents a classified complaint email
    result = graph.invoke({
        "sender": "john.smith@example.com",
        "subject": "Product not working",
        "body": """Hi,

I received my order yesterday but the product is defective.
It won't turn on at all. I've tried multiple outlets and nothing works.

Please help me get a replacement or refund.

Thanks,
John""",
        "classification": {
            "category": "complaint",
            "priority": "high",
            "confidence": 0.95
        }
    })

    # Display results
    print("=" * 60)
    print("EMAIL RESPONDER RESULTS")
    print("=" * 60)
    print(f"Original Sender:  {result['sender']}")
    print(f"Original Subject: {result['subject']}")
    print(f"Category:         {result['classification']['category']}")
    print(f"Priority:         {result['classification']['priority']}")
    print("-" * 60)

    if result.get("error"):
        print(f"Error: {result['error']}")
    elif result.get("formatted_email"):
        print("GENERATED RESPONSE:")
        print("-" * 60)
        print(result["formatted_email"])
    else:
        print("No response generated (e.g., spam email)")

    print("=" * 60)

    return result


if __name__ == "__main__":
    main()
