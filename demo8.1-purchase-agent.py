"""
Demo 8 – Resumable AI Procurement Agent

This program shows a procurement workflow where:
- an employee requests devices
- the system checks vendors and prices
- if the cost is more than 10,000 euros, manager approval is needed
- if approved, a purchase order is created
- at the end, the employee gets a notification

Bonus part:
- supports onboarding kit with laptop + smartphone
- uses parallel branches in LangGraph for different categories
"""

import sys
import os
import time
import re
import operator
from typing import TypedDict, List, Dict, Annotated

import requests

from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import interrupt, Command, Send
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.tools import tool


# ------------------------------
# State of the whole workflow
# ------------------------------

class ProcurementState(TypedDict, total=False):
    request: str
    vendors: List[Dict]
    categories: List[str]
    quantity: int

   
    quotes: Annotated[List[Dict], operator.add]

    best_quote: Dict
    approval_status: str
    po_number: str
    notification: str

    
    category: str


# LLM setup


llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash-lite")



# Helper functions


def extract_quantity(request: str) -> int:
    """
    This function finds the first number from the request.
    Example:
    "Order 50 laptops" -> 50
    "Onboard 10 engineers" -> 10
    """
    match = re.search(r"\b(\d+)\b", request)
    if match:
        qty = int(match.group(1))
        print(f"   [Parser] Extracted quantity from request: {qty}")
        return qty

    print("   [Parser] No quantity found in request, defaulting to 1")
    return 1


def detect_categories(request: str) -> List[str]:
    """
    This function checks what type of devices are needed.
    It can detect laptops and smartphones from the request text.
    """
    req = request.lower()
    categories = []

    if "laptop" in req:
        categories.append("laptops")

    if "smartphone" in req or "phone" in req:
        categories.append("smartphones")

    # if nothing is written clearly, assume laptops
    if not categories:
        categories = ["laptops"]

    print(f"   [Parser] Detected categories: {categories}")
    return categories


def get_dummyjson_url(category: str) -> str:
    """
    Returns the correct dummyjson URL based on category.
    """
    if category == "laptops":
        return "https://dummyjson.com/products/category/laptops"
    if category == "smartphones":
        return "https://dummyjson.com/products/category/smartphones"
    raise ValueError(f"Unsupported category: {category}")


@tool
def get_unit_price(vendor: str, category: str) -> Dict:
    """
    This tool gets product price data from dummyjson.
    It returns the cheapest product for that category.
    """
    print(f"   [Tool] Looking up {category} unit price for vendor '{vendor}' via dummyjson...")

    try:
        resp = requests.get(get_dummyjson_url(category), timeout=10)
        resp.raise_for_status()
        data = resp.json()
        products = data.get("products", [])

        if not products:
            print(f"   [Tool WARN] No products found for category '{category}'.")
            return {
                "name": f"Default {vendor} {category[:-1]}",
                "price": 300.0 if category == "laptops" else 200.0,
                "delivery_days": 10,
                "category": category,
            }

        eligible_products = []
        for p in products:
            eligible_products.append({
                "title": p.get("title", f"{vendor} {category[:-1]}"),
                "price": float(p.get("price", 300.0 if category == "laptops" else 200.0)),
                # dummyjson does not give delivery date, so here I used 10 days
                "delivery_days": 10,
            })

        if not eligible_products:
            print(f"   [Tool WARN] No eligible products found for '{category}', using fallback.")
            return {
                "name": f"Default {vendor} {category[:-1]}",
                "price": 300.0 if category == "laptops" else 200.0,
                "delivery_days": 10,
                "category": category,
            }

        cheapest = min(eligible_products, key=lambda p: p["price"])

        print(
            f"   [Tool] Cheapest {category[:-1]}: {cheapest['title']} "
            f"at €{cheapest['price']} ({cheapest['delivery_days']} days)"
        )

        return {
            "name": cheapest["title"],
            "price": cheapest["price"],
            "delivery_days": cheapest["delivery_days"],
            "category": category,
        }

    except Exception as e:
        print(f"   [Tool WARN] Error fetching dummyjson {category}: {e}")
        return {
            "name": f"Default {vendor} {category[:-1]}",
            "price": 300.0 if category == "laptops" else 200.0,
            "delivery_days": 10,
            "category": category,
        }


def build_combined_best_quote(quotes: List[Dict], quantity: int) -> Dict:
    """
    If there are multiple categories, this function combines them
    into one final order summary.
    """
    items = []
    total = 0.0
    max_delivery_days = 0
    vendors_used = []

    for q in quotes:
        items.append({
            "category": q["category"],
            "vendor": q["vendor"],
            "product_name": q["product_name"],
            "unit_price": q["unit_price"],
            "quantity": q["quantity"],
            "total": q["total"],
            "delivery_days": q["delivery_days"],
        })
        total += q["total"]
        max_delivery_days = max(max_delivery_days, q["delivery_days"])
        vendors_used.append(q["vendor"])

    return {
        "vendor": ", ".join(sorted(set(vendors_used))),
        "product_name": ", ".join(item["product_name"] for item in items),
        "quantity": quantity,
        "total": total,
        "delivery_days": max_delivery_days,
        "items": items,
    }


def format_items_for_display(items: List[Dict]) -> str:
    """
    Makes item list easy to print on screen.
    """
    lines = []
    for item in items:
        lines.append(
            f"{item['quantity']} x {item['product_name']} "
            f"({item['category']}) from {item['vendor']} "
            f"at €{item['unit_price']:.2f}/unit = €{item['total']:,.2f}"
        )
    return "\n".join(lines)



# Nodes of the graph


def lookup_vendors(state: ProcurementState) -> dict:
    """
    Step 1:
    Here the system checks available vendors,
    detects requested categories,
    and gets the quantity from the request.
    """
    print("\n[Step 1] Looking up approved vendors...")
    time.sleep(1)

    vendors = [
        {"name": "Dell", "id": "V-001", "category": "electronics", "rating": 4.5},
        {"name": "Lenovo", "id": "V-002", "category": "electronics", "rating": 4.3},
        {"name": "HP", "id": "V-003", "category": "electronics", "rating": 4.1},
    ]

    categories = detect_categories(state["request"])
    quantity = extract_quantity(state["request"])

    for v in vendors:
        print(f"   Found vendor: {v['name']} (rating {v['rating']})")

    return {
        "vendors": vendors,
        "categories": categories,
        "quantity": quantity,
    }


def route_categories_for_parallel_pricing(state: ProcurementState):
    """
    This part creates one parallel branch for each category.
    For example:
    - one branch for laptops
    - one branch for smartphones
    """
    print("\n[Routing] Launching parallel pricing lookups by category...")

    sends = []
    for category in state.get("categories", ["laptops"]):
        print(f"   -> Dispatching branch for category: {category}")
        sends.append(
            Send(
                "fetch_category_quote",
                {
                    "request": state["request"],
                    "vendors": state["vendors"],
                    "quantity": state["quantity"],
                    "category": category,
                },
            )
        )

    return sends


def fetch_category_quote(state: ProcurementState) -> dict:
    """
    Step 2:
    This node runs once for each category.
    It checks all vendors for that category,
    then selects the best quote for that one category.
    """
    category = state["category"]
    quantity = state["quantity"]
    vendors = [v["name"] for v in state["vendors"]]

    print(f"\n[Step 2:{category}] Fetching pricing in parallel branch...")
    time.sleep(0.5)

    category_quotes: List[Dict] = []

    for vendor in vendors:
        tool_result = get_unit_price.invoke({
            "vendor": vendor,
            "category": category,
        })

        product_name = tool_result["name"]
        unit_price = float(tool_result["price"])
        delivery_days = int(tool_result["delivery_days"])
        total = unit_price * quantity

        quote = {
            "vendor": vendor,
            "category": category,
            "product_name": product_name,
            "unit_price": unit_price,
            "total": total,
            "delivery_days": delivery_days,
            "quantity": quantity,
        }
        category_quotes.append(quote)

        print(
            f"   {vendor}: {product_name} ({category}) "
            f"€{unit_price:.2f}/unit x {quantity} = €{total:,.2f} "
            f"({delivery_days} day delivery)"
        )

    best_for_category = min(category_quotes, key=lambda q: q["total"])

    print(
        f"   [Best {category}] {best_for_category['vendor']} - "
        f"{best_for_category['product_name']} at €{best_for_category['total']:,.2f}"
    )

    # return as list because parallel branches will merge these
    return {"quotes": [best_for_category]}


def compare_quotes(state: ProcurementState) -> dict:
    """
    Step 3:
    After all parallel branches finish, this node compares results.
    If only one category exists, it uses that directly.
    If there are multiple categories, it combines them into one final order.
    """
    print("\n[Step 3] Comparing and merging best quotes...")
    time.sleep(0.5)

    quotes = state.get("quotes", [])
    quantity = state["quantity"]

    if not quotes:
        raise ValueError("No quotes available to compare.")

    if len(quotes) == 1:
        best = quotes[0]
        print(
            f"   Best quote: {best['vendor']} - {best['product_name']} "
            f"at €{best['total']:,.2f}"
        )
    else:
        best = build_combined_best_quote(quotes, quantity)
        print("   Combined best quote for multi-item onboarding:")
        print(format_items_for_display(best["items"]))
        print(f"   Combined total: €{best['total']:,.2f}")

    return {"best_quote": best}


def request_approval(state: ProcurementState) -> dict:
    """
    Step 4:
    If total cost is more than 10,000 euros,
    then manager approval is required here.
    """
    best = state["best_quote"]

    print("\n[Step 4] Order exceeds €10,000 — manager approval required!")
    print("   Sending approval request to manager...")

    amount_str = f"€{best['total']:,.2f}"
    delivery_str = f"{best['delivery_days']} business days"

    print("   ┌─────────────────────────────────────────────┐")
    print("   │  APPROVAL NEEDED                            │")
    print(f"   │  Vendor(s): {best['vendor']:<32}│")
    print(f"   │  Amount:    {amount_str:<32}│")
    print(f"   │  Delivery:  {delivery_str:<32}│")
    print("   └─────────────────────────────────────────────┘")

    if "items" in best:
        print("   Items:")
        for item in best["items"]:
            print(
                f"   - {item['quantity']} x {item['product_name']} "
                f"({item['category']}) from {item['vendor']}"
            )
    else:
        print(
            f"   Items: {best.get('quantity', 1)} x {best.get('product_name', 'N/A')}"
        )

    decision = interrupt({
        "message": f"Approve purchase order for €{best['total']:,.2f}?",
        "vendor": best["vendor"],
        "amount": best["total"],
        "product": best.get("product_name", "N/A"),
        "quantity": best.get("quantity", 1),
        "items": best.get("items", []),
    })

    print(f"\n[Step 4] Manager responded: {decision}")
    return {"approval_status": str(decision)}


def submit_purchase_order(state: ProcurementState) -> dict:
    """
    Step 5:
    If approval is not needed, or if manager approved,
    then purchase order is created here.
    """
    print("\n[Step 5] Submitting purchase order to ERP system...")
    time.sleep(1)

    po_number = "PO-2026-00342"
    best = state["best_quote"]

    print(f"   Purchase order created: {po_number}")
    print(f"   Total amount: €{best['total']:,.2f}")

    if "items" in best:
        print("   PO items:")
        for item in best["items"]:
            print(
                f"   - {item['quantity']} x {item['product_name']} "
                f"({item['category']}) from {item['vendor']} "
                f"= €{item['total']:,.2f}"
            )
    else:
        print(f"   Vendor: {best['vendor']}")
        print(f"   Item: {best['quantity']} x {best['product_name']}")

    return {"po_number": po_number}


def notify_employee(state: ProcurementState) -> dict:
    """
    Step 6:
    At the end the employee gets a message.
    It can be either approval or rejection.
    """
    print("\n[Step 6] Notifying employee...")

    best = state.get("best_quote", {})
    approval_status = state.get("approval_status", "")
    is_rejected = "reject" in approval_status.lower()

    if "items" in best:
        item_text = "; ".join(
            f"{item['quantity']} x {item['product_name']} ({item['category']})"
            for item in best["items"]
        )
    else:
        item_text = f"{best.get('quantity', 1)} x {best.get('product_name', 'laptops')}"

    if is_rejected:
        reason = approval_status or "The request was rejected by the manager."
        prompt = (
            "Write a brief, professional notification (2-3 sentences) to an employee "
            f"that their purchase request for {item_text} was rejected by the manager. "
            f"Include the reason: '{reason}'. Be empathetic but concise."
        )
    else:
        prompt = (
            "Write a brief, professional notification (2-3 sentences) to an employee "
            "that their purchase request has been approved and processed. "
            f"Details: {item_text}, total €{best.get('total', 0):,.2f}, "
            f"PO number {state.get('po_number', 'N/A')}, "
            f"delivery in {best.get('delivery_days', 'N/A')} business days."
        )

    response = llm.invoke(prompt)
    notification = str(response.content)

    print("   Employee notification sent:")
    print(f'   "{notification}"')

    return {"notification": notification}



# Routing functions


def route_after_compare(state: ProcurementState) -> str:
    """
    After comparing quotes, this checks whether approval is needed or not.
    """
    best = state["best_quote"]
    total = best["total"]

    if total > 10_000:
        print("\n[Routing] Total exceeds €10,000 → manager approval required.")
        return "needs_approval"

    print("\n[Routing] Total ≤ €10,000 → skip approval.")
    return "no_approval"


def route_after_approval(state: ProcurementState) -> str:
    """
    After manager reply, this checks if the request was approved or rejected.
    """
    status = state.get("approval_status", "").lower()

    if "reject" in status:
        print("\n[Routing] Manager rejected the purchase.")
        return "rejected"

    print("\n[Routing] Manager approved the purchase.")
    return "approved"



# Building the graph


builder = StateGraph(ProcurementState)

builder.add_node("lookup_vendors", lookup_vendors)
builder.add_node("fetch_category_quote", fetch_category_quote)
builder.add_node("compare_quotes", compare_quotes)
builder.add_node("request_approval", request_approval)
builder.add_node("submit_purchase_order", submit_purchase_order)
builder.add_node("notify_employee", notify_employee)

builder.add_edge(START, "lookup_vendors")

# from vendor lookup, create parallel branches for categories
builder.add_conditional_edges(
    "lookup_vendors",
    route_categories_for_parallel_pricing,
    ["fetch_category_quote"],
)

# after parallel branches finish, move to compare step
builder.add_edge("fetch_category_quote", "compare_quotes")

builder.add_conditional_edges(
    "compare_quotes",
    route_after_compare,
    {
        "needs_approval": "request_approval",
        "no_approval": "submit_purchase_order",
    },
)

builder.add_conditional_edges(
    "request_approval",
    route_after_approval,
    {
        "approved": "submit_purchase_order",
        "rejected": "notify_employee",
    },
)

builder.add_edge("submit_purchase_order", "notify_employee")
builder.add_edge("notify_employee", END)


# Checkpoint database settings


DB_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "procurement_checkpoints.db",
)
THREAD_ID = "procurement-thread-1"
config = {"configurable": {"thread_id": THREAD_ID}}



def run_first_invocation(graph):
    """
    First execution:
    starts the workflow
    and stops if approval is needed
    """
    print("=" * 60)
    print("  FIRST INVOCATION — Employee submits purchase request")
    print("=" * 60)

   
    # request_text = "Onboard 10 new engineers — each needs a laptop"

    # example with laptop + smartphone
    request_text = "Onboard 10 new engineers — each needs a laptop and a smartphone"

    # request_text = "Order 50 laptops for the new engineering team"

    print(f'\nEmployee request: "{request_text}"')

    result = graph.invoke(
        {"request": request_text, "quotes": []},
        config,
    )

    if "__interrupt__" in result:
        print("\n" + "=" * 60)
        print("AGENT SUSPENDED — waiting for manager approval")
        print("=" * 60)
        print("\n  The agent can stop here.")
        print("  The state is saved in SQLite.")
        print(f"  Checkpoint DB: {DB_PATH}")
        print(f"  Thread ID: {THREAD_ID}")
        print("\n  To continue later, run:")
        print(f"    python {os.path.basename(__file__)} --resume\n")
    else:
        print("\n" + "=" * 60)
        print("PROCUREMENT COMPLETE (no approval needed)")
        print("=" * 60)
        print(f"\n  PO Number:    {result.get('po_number', 'N/A')}")
        print(f"  Total:        €{result.get('best_quote', {}).get('total', 0):,.2f}")
        print(f"  Approval:     {result.get('approval_status', 'N/A')}")
        print()


def run_second_invocation(graph):
    """
    Second execution:
    loads saved state
    and continues from approval step
    """
    print("=" * 60)
    print("  SECOND INVOCATION — Manager responds")
    print("=" * 60)

    saved_state = graph.get_state(config)
    if not saved_state or not saved_state.values:
        print("\nNo saved state found! Run without --resume first.")
        return

    print("\nLoading state from checkpoint...")
    print(f"  ✓ Request: {saved_state.values.get('request', 'N/A')}")
    print(f"  ✓ Categories: {saved_state.values.get('categories', [])}")
    print(f"  ✓ Quotes received: {len(saved_state.values.get('quotes', []))}")

    best = saved_state.values.get("best_quote", {})
    print(f"  ✓ Current total: €{best.get('total', 0):,.2f}")
    print("\n  Pricing steps are not run again because state is already saved.\n")

    # use this for approval
    resume_value = "Approved — go ahead with the purchase."

    # use this for rejection


    print(f"Manager response: {resume_value}")
    time.sleep(1)

    result = graph.invoke(
        Command(resume=resume_value),
        config,
    )

    print("\n" + "=" * 60)
    print("PROCUREMENT COMPLETE")
    print("=" * 60)
    print(f"\n  PO Number:    {result.get('po_number', 'N/A')}")
    print(f"  Total:        €{result.get('best_quote', {}).get('total', 0):,.2f}")
    print(f"  Approval:     {result.get('approval_status', 'N/A')}")
    print()


if __name__ == "__main__":
    resume_mode = "--resume" in sys.argv

    # remove old checkpoint when starting fresh
    if not resume_mode and os.path.exists(DB_PATH):
        os.remove(DB_PATH)
        print("(Cleaned up old checkpoint DB)")

    with SqliteSaver.from_conn_string(DB_PATH) as checkpointer:
        graph = builder.compile(checkpointer=checkpointer)

        if resume_mode:
            run_second_invocation(graph)
        else:
            run_first_invocation(graph)