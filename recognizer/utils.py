def find_key(enum_cls, value):
    for key, member in enum_cls.__members__.items():
        if member.value == value:
            return member
    return None
