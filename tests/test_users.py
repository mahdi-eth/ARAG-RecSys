"""
=================== Test User Definitions =================
Predefined user profiles for testing ARAG pipeline
"""
from src.data.seed_data import get_all_test_users

# Re-export for convenience
__all__ = ["get_all_test_users", "get_test_user_by_id"]


def get_test_user_by_id(user_id: str):
    """Get test user by ID"""
    users = get_all_test_users()
    for user in users:
        if user.id == user_id:
            return user
    return None

