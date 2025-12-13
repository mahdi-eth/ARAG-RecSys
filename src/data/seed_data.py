"""
=================== Synthetic Data Generation =================
Generate items and test users for ARAG system
"""
import random
from datetime import datetime, timedelta
from typing import List
from src.data.models import Item, User, Interaction


# Item templates for generation
ITEM_TEMPLATES = {
    "electronics": {
        "categories": ["Gaming", "Computers", "Audio", "Smart Home", "Mobile"],
        "titles": [
            "Wireless Gaming Mouse", "Mechanical Keyboard RGB", "Gaming Headset 7.1",
            "4K Gaming Monitor", "Ergonomic Office Chair", "Standing Desk Converter",
            "USB-C Hub", "Wireless Charger", "Bluetooth Speaker", "Smart Watch",
            "Laptop Stand", "Webcam HD", "Microphone USB", "Tablet Stand",
            "Cable Management", "Desk Mat", "Monitor Arm", "LED Strip Lights",
        ],
        "attributes": ["wireless", "RGB", "ergonomic", "4K", "USB-C", "bluetooth"],
    },
    "clothing": {
        "categories": ["Activewear", "Casual", "Formal", "Outdoor", "Athletic"],
        "titles": [
            "Athletic Running Shoes", "Yoga Mat Premium", "Workout Leggings",
            "Sports Bra High Support", "Gym Bag Large", "Water Bottle Insulated",
            "Sweat-Wicking T-Shirt", "Training Shorts", "Compression Socks",
            "Fitness Tracker Band", "Resistance Bands Set", "Dumbbells Adjustable",
        ],
        "attributes": ["breathable", "moisture-wicking", "compression", "lightweight"],
    },
    "home": {
        "categories": ["Furniture", "Decor", "Kitchen", "Bedding", "Storage"],
        "titles": [
            "Minimalist Desk Lamp", "Plant Stand Modern", "Throw Pillow Set",
            "Wall Art Abstract", "Storage Baskets", "Desk Organizer",
            "Candle Set Scented", "Rug Area Modern", "Curtains Blackout",
            "Wall Clock Minimal", "Vase Ceramic", "Bookshelf Floating",
        ],
        "attributes": ["minimalist", "modern", "eco-friendly", "sustainable"],
    },
}


def generate_items(count: int = 800) -> List[Item]:
    """
    Generate synthetic e-commerce items
    
    Args:
        count: Number of items to generate
    
    Returns:
        List of Item objects
    """
    items = []
    random.seed(42)  # Reproducible
    
    for i in range(count):
        # Select category
        category_group = random.choice(list(ITEM_TEMPLATES.keys()))
        templates = ITEM_TEMPLATES[category_group]
        category = random.choice(templates["categories"])
        title = random.choice(templates["titles"])
        
        # Generate description
        attrs = random.sample(templates["attributes"], k=random.randint(1, 3))
        description = (
            f"High-quality {title.lower()}. Features: {', '.join(attrs)}. "
            f"Perfect for {category.lower()} enthusiasts. "
            f"Designed with attention to detail and user experience."
        )
        
        # Generate price
        price = round(random.uniform(15.0, 300.0), 2)
        
        # Generate attributes
        attributes = {
            "color": random.choice(["black", "white", "gray", "blue", "red"]),
            "material": random.choice(["plastic", "metal", "fabric", "wood"]),
            "size": random.choice(["small", "medium", "large"]),
        }
        attributes.update({attr: True for attr in attrs})
        
        item = Item(
            id=f"item_{i:04d}",
            title=title,
            description=description,
            category=category,
            price=price,
            attributes=attributes,
        )
        items.append(item)
    
    return items


def create_test_user_tech_enthusiast() -> User:
    """Tech enthusiast with gaming/tech focus"""
    user = User(id="tech_enthusiast_001")
    
    # Long-term history (last 6 months)
    items = generate_items(1000)
    tech_items = [item for item in items if "electronics" in item.category.lower() or 
                   any(kw in item.title.lower() for kw in ["gaming", "keyboard", "mouse", "monitor", "headset"])]
    
    base_date = datetime.now() - timedelta(days=180)
    for i, item in enumerate(random.sample(tech_items, min(50, len(tech_items)))):
        timestamp = base_date + timedelta(days=random.randint(0, 180))
        interaction = Interaction(
            item_id=item.id,
            timestamp=timestamp,
            interaction_type=random.choice(["purchase", "view", "cart"]),
        )
        user.long_term_history.append(interaction)
    
    # Session history (last 10 interactions)
    session_items = random.sample(tech_items, min(10, len(tech_items)))
    for item in session_items:
        interaction = Interaction(
            item_id=item.id,
            timestamp=datetime.now() - timedelta(hours=random.randint(1, 48)),
            interaction_type="view",
        )
        user.session_history.append(interaction)
    
    return user


def create_test_user_minimalist() -> User:
    """Minimalist with simple, eco-friendly preferences"""
    user = User(id="minimalist_001")
    
    items = generate_items(1000)
    minimalist_items = [
        item for item in items
        if any(kw in str(item.attributes.values()).lower() or 
               kw in item.description.lower() or
               kw in item.title.lower()
               for kw in ["minimalist", "eco-friendly", "sustainable", "simple"])
    ]
    
    base_date = datetime.now() - timedelta(days=180)
    for i, item in enumerate(random.sample(minimalist_items, min(40, len(minimalist_items)))):
        timestamp = base_date + timedelta(days=random.randint(0, 180))
        interaction = Interaction(
            item_id=item.id,
            timestamp=timestamp,
            interaction_type=random.choice(["purchase", "view"]),
        )
        user.long_term_history.append(interaction)
    
    session_items = random.sample(minimalist_items, min(10, len(minimalist_items)))
    for item in session_items:
        interaction = Interaction(
            item_id=item.id,
            timestamp=datetime.now() - timedelta(hours=random.randint(1, 48)),
            interaction_type="view",
        )
        user.session_history.append(interaction)
    
    return user


def create_test_user_fitness() -> User:
    """Fitness-focused user"""
    user = User(id="fitness_focus_001")
    
    items = generate_items(1000)
    fitness_items = [
        item for item in items
        if any(kw in item.title.lower() or kw in item.category.lower()
               for kw in ["fitness", "workout", "athletic", "gym", "yoga", "running", "sports"])
    ]
    
    base_date = datetime.now() - timedelta(days=180)
    for i, item in enumerate(random.sample(fitness_items, min(45, len(fitness_items)))):
        timestamp = base_date + timedelta(days=random.randint(0, 180))
        interaction = Interaction(
            item_id=item.id,
            timestamp=timestamp,
            interaction_type=random.choice(["purchase", "view", "cart"]),
        )
        user.long_term_history.append(interaction)
    
    session_items = random.sample(fitness_items, min(10, len(fitness_items)))
    for item in session_items:
        interaction = Interaction(
            item_id=item.id,
            timestamp=datetime.now() - timedelta(hours=random.randint(1, 48)),
            interaction_type="view",
        )
        user.session_history.append(interaction)
    
    return user


def create_test_user_home_decorator() -> User:
    """Home decorator with style focus"""
    user = User(id="home_decorator_001")
    
    items = generate_items(1000)
    home_items = [
        item for item in items
        if "home" in item.category.lower() or
        any(kw in item.title.lower() for kw in ["lamp", "pillow", "rug", "art", "decor", "furniture"])
    ]
    
    base_date = datetime.now() - timedelta(days=180)
    for i, item in enumerate(random.sample(home_items, min(55, len(home_items)))):
        timestamp = base_date + timedelta(days=random.randint(0, 180))
        interaction = Interaction(
            item_id=item.id,
            timestamp=timestamp,
            interaction_type=random.choice(["purchase", "view", "cart"]),
        )
        user.long_term_history.append(interaction)
    
    session_items = random.sample(home_items, min(10, len(home_items)))
    for item in session_items:
        interaction = Interaction(
            item_id=item.id,
            timestamp=datetime.now() - timedelta(hours=random.randint(1, 48)),
            interaction_type="view",
        )
        user.session_history.append(interaction)
    
    return user


def get_all_test_users() -> List[User]:
    """Get all predefined test users"""
    return [
        create_test_user_tech_enthusiast(),
        create_test_user_minimalist(),
        create_test_user_fitness(),
        create_test_user_home_decorator(),
    ]

