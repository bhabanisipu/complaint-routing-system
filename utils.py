def format_eta(days):

    return f"{round(days)} Days"


def validate_input(text):

    if text.strip() == "":
        return False

    return True