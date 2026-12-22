from app.query import QueryProcessor


def main():

    processor = QueryProcessor()

    while True:

        question = input(
            "\nEnter your question (type exit to quit): "
        )

        if question.lower() == "exit":
            break

        answer = processor.process_query(question)

        print("\n========== ANSWER ==========")
        print(answer)


if __name__ == "__main__":
    main()