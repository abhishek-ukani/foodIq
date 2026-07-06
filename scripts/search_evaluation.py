#!/usr/bin/env python3
"""
Milestone 1 — Search Evaluation Harness

Runs a suite of 20 hand-labeled semantic search queries against the retriever,
measures whether the expected item is returned in the top-5 results,
and reports the final success rate (Success@5 / Recall@5).
"""

import sys
from retriever import search_menu

# Hand-labeled query -> expected item name (ground truth)
EVAL_DATASET = [
    ("gujarati milk dessert flavored with cardamom", "Basundi"),
    ("sweet fried gram flour pearls with saffron", "Boondi"),
    ("stuffed ladies finger okra spiced", "Bharela Bhinda"),
    ("potatoes cooked with fenugreek leaves", "Aloo Methi"),
    ("stuffed eggplants with peanut and coconut", "Bharela Ringan"),
    ("traditional winter sweet made of urad flour", "Adadiya Paak"),
    ("chilled mixed seasonal fruits with cream", "Fruit Salad"),
    ("okra curry cooked in curd yogurt", "Dahi Bhindi"),
    ("gujarati style spiced chickpea curry", "Chana Nu Shaak"),
    ("fresh tuvar lilva spicy semi dry curry", "Lilva Kachori Curry"),
    ("simple potato curry with turmeric and chili", "Batata Nu Shaak"),
    ("flatbread soft thepla served with curry", "Methi Thepla"),
    ("kathiyavadi meal with rotli and potato", "Kathiyavadi Thali"),
    ("sweet rice pudding dessert with dry fruits", "Doodh Pak"),
    ("winter sweet with urad flour and ghee", "Adadiya Paak"),
    ("stuffed brinjal curry", "Bharela Ringan"),
    ("okra with stuffed gram flour", "Bharela Bhinda"),
    ("chilled fruit cream dessert", "Fruit Salad"),
    ("traditional gujarati thali combo", "Kathiyavadi Thali"),
    ("chickpeas in tomato onion gravy", "Chana Nu Shaak")
]

def run_evaluation():
    print("Starting search evaluation over 20 hand-labeled queries...")
    print("-" * 70)
    
    total = len(EVAL_DATASET)
    passed = 0
    
    # We'll print a clean report table
    print(f"{'Query':<45} | {'Expected Item':<20} | {'Found Rank':<10} | {'Status':<6}")
    print("-" * 88)
    
    for query, expected in EVAL_DATASET:
        # Fetch top 5 results
        results = search_menu(query, k=5)
        
        # Check if the expected item is in the results and at what index (rank)
        found_rank = None
        for rank, res in enumerate(results, 1):
            # Case-insensitive substring match to be robust to minor naming variations
            if expected.lower() in res['name'].lower():
                found_rank = rank
                break
                
        if found_rank is not None:
            passed += 1
            status = "PASS"
            rank_str = f"Rank {found_rank}"
        else:
            status = "FAIL"
            rank_str = "Not Found"
            
        print(f"{query[:43]:<45} | {expected:<20} | {rank_str:<10} | {status:<6}")
        
    accuracy = (passed / total) * 100
    print("-" * 88)
    print(f"Evaluation Summary:")
    print(f"Total Test Cases: {total}")
    print(f"Passed (in top-5): {passed}")
    print(f"Failed:           {total - passed}")
    print(f"Success@5 Rate:   {accuracy:.2f}%")
    print("-" * 88)
    
    return accuracy

if __name__ == "__main__":
    run_evaluation()
