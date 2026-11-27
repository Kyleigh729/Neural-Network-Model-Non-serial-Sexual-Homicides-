# ============================================================
# NEURAL NETWORK WITH BACKPROPAGATION
# Based on Mjanes, Beauregard, and Martineau (2017)
#
# Article:
# "Revisiting the Organized/Disorganized Model
#  of Sexual Homicide"
#
# IMPORTANT:
# This model uses 30 descriptive characteristics and their
# published prevalence percentages from the article.
#
# It does NOT use the original 350 individual case records.
# It does NOT classify offenders as organized or disorganized.
#
# The 20% classification threshold is an artificial rule
# created for this educational demonstration.
# ============================================================


# 1. INSTALL AND LOAD PACKAGES

required_packages <- c(
  "tidyverse",
  "gganimate",
  "gifski",
  "viridis"
)

missing_packages <- required_packages[
  !(required_packages %in% installed.packages()[, "Package"])
]

if (length(missing_packages) > 0) {
  install.packages(missing_packages)
}

invisible(lapply(required_packages, library, character.only = TRUE))


# 2. SET RANDOM SEED

set.seed(123)


# 3. ENTER ARTICLE DATA

article_data <- data.frame(
  
  variable = c(
    "Victim is female",
    "Victim is a stranger",
    "Victim is an acquaintance",
    "Victim is a sex-trade worker",
    
    "Cleaned self and/or scene",
    "Disposed of body",
    "Body moved",
    "Destroyed/removed forensic evidence",
    
    "Beating",
    "Stabbing",
    "Strangulation",
    "Asphyxiation",
    "Gunshot",
    "Biting",
    
    "Administered drug to victim",
    "Use of gags/blindfolds",
    
    "Vaginal intercourse",
    "Anal intercourse",
    "Fellatio",
    "Fondling",
    "Inanimate object insertion",
    
    "Victim targeted",
    "Offender used con",
    "Victim surprised",
    "Victim blitzed",
    
    "Mutilate genitalia",
    "Overkill",
    "Postmortem sexual activity",
    "Dismemberment",
    "Items taken from victim/offense"
  ),
  
  domain = c(
    rep("Victimology", 4),
    rep("Detection Avoidance", 4),
    rep("Type of Violence", 6),
    rep("Control", 2),
    rep("Sexual Activities", 5),
    rep("Offender Approach", 4),
    rep("Postmortem Activities", 5)
  ),
  
  prevalence = c(
    89.7, 25.7, 33.1, 17.7,
    4.3, 11.1, 34.0, 27.1,
    47.1, 26.3, 41.75, 12.9, 4.6, 7.4,
    3.4, 8.0,
    46.3, 16.3, 8.6, 9.1, 11.7,
    18.9, 40.6, 7.1, 12.3,
    5.4, 43.1, 10.6, 6.3, 37.7
  )
)


# 4. LABEL AND PREPARE ARTICLE DATA

article_data <- article_data %>%
  mutate(
    domain = factor(
      domain,
      levels = c(
        "Victimology",
        "Detection Avoidance",
        "Type of Violence",
        "Control",
        "Sexual Activities",
        "Offender Approach",
        "Postmortem Activities"
      )
    ),
    
    domain_code = as.numeric(domain),
    
    # Artificial classification rule:
    # 0 = prevalence below 20%
    # 1 = prevalence at or above 20%
    
    target = ifelse(prevalence >= 20, 1, 0),
    
    target_label = ifelse(
      target == 1,
      "At or above 20%",
      "Below 20%"
    )
  )


# 5. CREATE NEURAL NETWORK INPUTS

# Input 1:
# Article-reported characteristic prevalence.
#
# Input 2:
# Numerical code representing the article's seven domains.
#
# These are article-level descriptive inputs, NOT individual cases.

X <- as.matrix(
  article_data %>%
    transmute(
      article_prevalence = prevalence / 100,
      article_domain_code = domain_code / 7
    )
)

y <- matrix(article_data$target, ncol = 1)

n_samples <- nrow(X)


# Give the inputs descriptive names for reference.

input_labels <- c(
  "Article prevalence (%)",
  "Article characteristic domain"
)


# 6. DEFINE NEURAL NETWORK ARCHITECTURE

input_size <- 2
hidden_size <- 4
output_size <- 1


# 7. INITIALIZE WEIGHTS AND BIASES

init_weights <- function(in_size, out_size) {
  matrix(
    rnorm(in_size * out_size, mean = 0, sd = 0.5),
    nrow = in_size,
    ncol = out_size
  )
}

W1 <- init_weights(input_size, hidden_size)
b1 <- matrix(0, nrow = 1, ncol = hidden_size)

W2 <- init_weights(hidden_size, output_size)
b2 <- matrix(0, nrow = 1, ncol = output_size)


# 8. ACTIVATION FUNCTION AND DERIVATIVE

sigmoid <- function(x) {
  1 / (1 + exp(-x))
}

sigmoid_derivative <- function(x) {
  x * (1 - x)
}


# 9. FORWARD PROPAGATION

forward_prop <- function(X, W1, b1, W2, b2) {
  
  z1 <- sweep(X %*% W1, 2, as.numeric(b1), "+")
  
  a1 <- sigmoid(z1)
  
  z2 <- sweep(a1 %*% W2, 2, as.numeric(b2), "+")
  
  a2 <- sigmoid(z2)
  
  list(
    a1 = a1,
    a2 = a2
  )
}


# 10. BACKPROPAGATION

backprop <- function(X, y, a1, a2, W1, W2) {
  
  m <- nrow(X)
  
  dz2 <- a2 - y
  
  dW2 <- t(a1) %*% dz2 / m
  db2 <- colMeans(dz2)
  
  dz1 <- (dz2 %*% t(W2)) *
    sigmoid_derivative(a1)
  
  dW1 <- t(X) %*% dz1 / m
  db1 <- colMeans(dz1)
  
  list(
    dW1 = dW1,
    db1 = db1,
    dW2 = dW2,
    db2 = db2
  )
}


# 11. TRAINING FUNCTION

train <- function(
    X, y, W1, b1, W2, b2,
    learning_rate = 0.5,
    epochs = 1500
) {
  
  loss_history <- data.frame()
  
  weight_history <- vector("list", epochs)
  
  for (epoch in 1:epochs) {
    
    # Forward propagation
    
    output <- forward_prop(X, W1, b1, W2, b2)
    
    a1 <- output$a1
    a2 <- output$a2
    
    
    # Backpropagation
    
    grads <- backprop(X, y, a1, a2, W1, W2)
    
    
    # Update weights and biases
    
    W1 <- W1 - learning_rate * grads$dW1
    b1 <- b1 - learning_rate * grads$db1
    
    W2 <- W2 - learning_rate * grads$dW2
    b2 <- b2 - learning_rate * grads$db2
    
    
    # Calculate binary cross-entropy loss
    
    a2_safe <- pmin(pmax(a2, 1e-7), 1 - 1e-7)
    
    loss <- mean(
      -(y * log(a2_safe) +
          (1 - y) * log(1 - a2_safe))
    )
    
    loss_history <- rbind(
      loss_history,
      data.frame(
        epoch = epoch,
        loss = loss
      )
    )
    
    
    # Create meaningful labels for input-to-hidden weights
    
    input_hidden_labels <- expand.grid(
      input = input_labels,
      hidden = paste("Hidden neuron", 1:hidden_size)
    )
    
    input_hidden_labels$weight <- paste(
      input_hidden_labels$input,
      "to",
      input_hidden_labels$hidden
    )
    
    input_hidden_labels$value <- as.vector(W1)
    
    input_hidden_labels$layer <- "Article Inputs to Hidden Layer"
    
    
    # Create meaningful labels for hidden-to-output weights
    
    hidden_output_labels <- data.frame(
      weight = paste(
        "Hidden neuron",
        1:hidden_size,
        "to Output neuron"
      ),
      
      value = as.vector(W2),
      
      layer = "Hidden Layer to Classification Output"
    )
    
    
    # Save weights for animation
    
    weight_history[[epoch]] <- bind_rows(
      input_hidden_labels %>%
        transmute(
          epoch = epoch,
          weight,
          value,
          layer
        ),
      
      hidden_output_labels %>%
        transmute(
          epoch = epoch,
          weight,
          value,
          layer
        )
    )
    
  }
  
  list(
    W1 = W1,
    b1 = b1,
    W2 = W2,
    b2 = b2,
    loss_history = loss_history,
    weight_history = bind_rows(weight_history)
  )
}


# 12. TRAIN THE NEURAL NETWORK

cat("\nTraining neural network...\n")

result <- train(
  X = X,
  y = y,
  W1 = W1,
  b1 = b1,
  W2 = W2,
  b2 = b2,
  learning_rate = 0.5,
  epochs = 1500
)

cat("\nTraining completed!\n")


# 13. GENERATE NETWORK PREDICTIONS

final_output <- forward_prop(
  X,
  result$W1,
  result$b1,
  result$W2,
  result$b2
)

article_data$predicted_probability <-
  as.numeric(final_output$a2)

article_data$predicted_class <- ifelse(
  article_data$predicted_probability >= 0.5,
  1,
  0
)

article_data$predicted_label <- ifelse(
  article_data$predicted_class == 1,
  "At or above 20%",
  "Below 20%"
)


# Display results

cat("\nNEURAL NETWORK RESULTS:\n")

print(
  article_data %>%
    select(
      variable,
      domain,
      prevalence,
      target_label,
      predicted_probability,
      predicted_label
    )
)


# 14. GRAPH ALL 30 ARTICLE CHARACTERISTICS

# This graph displays the actual percentages entered from the article.
# It is separate from the neural network training animation.

article_plot <- ggplot(
  article_data,
  aes(
    x = prevalence,
    y = reorder(variable, prevalence),
    color = domain
  )
) +
  
  geom_point(size = 3) +
  
  geom_vline(
    xintercept = 20,
    linetype = "dashed",
    color = "black",
    linewidth = 0.8
  ) +
  
  geom_text(
    aes(label = paste0(prevalence, "%")),
    hjust = -0.35,
    size = 3
  ) +
  
  scale_x_continuous(
    limits = c(0, 105),
    breaks = seq(0, 100, 10)
  ) +
  
  labs(
    title = "Sexual Homicide Characteristics Reported in Mjanes et al. (2017)",
    
    subtitle = paste(
      "Published descriptive prevalence percentages",
      "| Dashed line = artificial 20% demonstration threshold"
    ),
    
    x = "Percentage of cases reported in the article",
    
    y = "Article-reported characteristic",
    
    color = "Article domain",
    
    caption = paste(
      "Source: Mjanes, Beauregard, and Martineau (2017).",
      "The 20% line was added for this educational model;",
      "it is not an article-defined classification."
    )
  ) +
  
  theme_minimal(base_size = 11) +
  
  theme(
    legend.position = "bottom",
    axis.text.y = element_text(size = 9)
  )

print(article_plot)


# Save article characteristics graph

ggsave(
  "article_characteristics_labeled.png",
  plot = article_plot,
  width = 12,
  height = 10,
  dpi = 300
)


# 15. DISPLAY NEURAL NETWORK TRAINING LOSS

loss_plot <- ggplot(
  result$loss_history,
  aes(x = epoch, y = loss)
) +
  
  geom_line(linewidth = 1) +
  
  labs(
    title = "Neural Network Training Loss",
    
    subtitle = paste(
      "Backpropagation learning from article-reported",
      "characteristic prevalence and domain codes"
    ),
    
    x = "Training Epoch",
    
    y = "Binary Cross-Entropy Loss",
    
    caption = paste(
      "The model learns the artificial 20% prevalence rule.",
      "This is not an analysis of individual homicide cases."
    )
  ) +
  
  theme_minimal(base_size = 13)

print(loss_plot)


# 16. ANIMATE THE WEIGHT CHANGES

weight_plot <- ggplot(
  result$weight_history,
  aes(
    x = epoch,
    y = value,
    color = weight,
    group = weight
  )
) +
  
  geom_line(linewidth = 0.7) +
  
  facet_wrap(
    ~layer,
    scales = "free_y",
    ncol = 1
  ) +
  
  scale_color_viridis_d() +
  
  labs(
    title = "Neural Network: Changes in Connection Weights",
    
    subtitle = "Training epoch: {frame_along}",
    
    x = "Training Epoch",
    
    y = "Connection Weight Value",
    
    color = "Connection",
    
    caption = paste(
      "Input 1 = article prevalence; Input 2 = article domain.",
      "Output = artificial 20% threshold classification."
    )
  ) +
  
  theme_minimal(base_size = 12) +
  
  theme(
    legend.position = "bottom",
    strip.text = element_text(face = "bold")
  ) +
  
  transition_reveal(epoch)


# 17. CREATE AND SAVE THE ANIMATION

cat("\nCreating animation...\n")

network_animation <- animate(
  weight_plot,
  nframes = 120,
  fps = 15,
  width = 1100,
  height = 750,
  renderer = gifski_renderer()
)

anim_save(
  "article_neural_network_training.gif",
  animation = network_animation
)

cat("\nAnimation saved as:\n")
cat("article_neural_network_training.gif\n")


# 18. DISPLAY FINAL TRAINING INFORMATION

cat("\nFINAL TRAINING LOSS:\n")

print(tail(result$loss_history, 1))


cat("\nNUMBER OF ARTICLE CHARACTERISTICS USED:\n")

print(n_samples)


cat("\nARTICLE DOMAINS REPRESENTED:\n")

print(levels(article_data$domain))


cat("\nNETWORK ARCHITECTURE:\n")

cat(input_size, "input neurons:\n")
cat("- Article-reported prevalence percentage\n")
cat("- Article characteristic domain\n")

cat(hidden_size, "hidden neurons\n")

cat(output_size, "output neuron:\n")
cat("- Artificial 20% prevalence classification\n")


cat("\nFILES CREATED:\n")

cat("- article_neural_network_training.gif\n")
cat("- article_characteristics_labeled.png\n")


cat("\nIMPORTANT RESEARCH LIMITATION:\n")

cat(
  "This model uses published aggregate percentages,",
  "not the original individual case records.\n"
)

cat(
  "The 20% threshold is an educational rule,",
  "not a classification established by Mjanes et al.\n"
)

cat(
  "The model does not identify organized or disorganized offenders.\n"
)
